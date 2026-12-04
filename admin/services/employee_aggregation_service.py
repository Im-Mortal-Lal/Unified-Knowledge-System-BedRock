import csv
import io
import re
from collections import Counter
from pathlib import PurePosixPath

from services.pdf_service import process_pdf
from services.privacy_service import redact_sensitive_data
from services.s3_service import get_original_document


_EMPLOYEE_FILE_WORDS = re.compile(
    r"\b(employee|employees|staff|personnel|workforce|roster|payroll)\b",
    re.IGNORECASE,
)
_COUNT_QUESTION = re.compile(
    r"\b(total|count|number|how\s+many|unique|department[- ]wise|"
    r"by\s+department|by\s+location|per\s+department|per\s+location|"
    r"employees?\s+present)\b",
    re.IGNORECASE,
)
_FIELD_ALIASES = {
    "employee_id": {
        "employee_id", "employeeid", "emp_id", "empid", "emp_no",
        "staff_id", "personnel_id", "worker_id", "associate_id",
        "employee_number", "employee_no", "emp_number",
    },
    "name": {
        "employee_name", "emp_name", "staff_name", "personnel_name",
        "full_name", "name", "employee",
    },
    "first_name": {"first_name", "firstname", "given_name"},
    "last_name": {"last_name", "lastname", "surname", "family_name"},
    "department": {"department", "dept", "business_unit", "division"},
    "location": {"location", "work_location", "office", "site", "city", "branch"},
    "status": {
        "status", "employment_status", "employee_status", "work_status",
        "active_status",
    },
}


def _is_employee_filename(filename):
    return bool(_EMPLOYEE_FILE_WORDS.search(re.sub(r"[_-]+", " ", filename)))


def is_employee_count_question(question):
    return bool(
        isinstance(question, str)
        and re.search(r"\b(employee|employees|staff|workforce)\b", question, re.I)
        and _COUNT_QUESTION.search(question)
    )


def _normalize_header(value):
    return re.sub(r"[^a-z0-9]+", "_", (value or "").strip().lower()).strip("_")


def _field_map(headers):
    normalized = [_normalize_header(header) for header in headers]
    mapped = {}
    for field, aliases in _FIELD_ALIASES.items():
        for index, header in enumerate(normalized):
            if header in aliases:
                mapped[field] = index
                break
    if "employee_id" not in mapped and "id" in normalized:
        if "name" in mapped or ("department" in mapped and "location" in mapped):
            mapped["employee_id"] = normalized.index("id")
    if "name" not in mapped and "first_name" in mapped and "last_name" in mapped:
        mapped["name"] = -1
    return mapped


def _record(values, fields, document, row_number):
    def get(field):
        index = fields.get(field)
        if index is None:
            return ""
        if index == -1 and field == "name":
            first = values[fields["first_name"]] if "first_name" in fields else ""
            last = values[fields["last_name"]] if "last_name" in fields else ""
            return f"{first} {last}".strip()
        return values[index].strip() if index < len(values) else ""

    return {
        "employee_id": get("employee_id"),
        "name": get("name"),
        "department": get("department"),
        "location": get("location"),
        "status": get("status"),
        "document_id": document["document_id"],
        "filename": document["filename"],
        "row": row_number,
    }


def _parse_csv(content, document):
    text = content.decode("utf-8-sig")
    reader = csv.reader(io.StringIO(text, newline=""))
    headers = next(reader, [])
    if not headers:
        return [], False, "CSV has no header row."

    fields = _field_map(headers)
    is_candidate = bool(
        _is_employee_filename(document["filename"])
        or (
            (
                "employee_id" in fields
                and (
                    "name" in fields
                    or "department" in fields
                    or "location" in fields
                )
            )
            or (
                "name" in fields
                and ("department" in fields or "location" in fields)
            )
        )
    )
    if not is_candidate:
        return [], False, None

    records = []
    for row_number, values in enumerate(reader, start=2):
        if not any(value.strip() for value in values):
            continue
        if len(values) != len(headers):
            return (
                [],
                True,
                f"CSV row {row_number} has a different number of columns than its header.",
            )
        records.append(_record(values, fields, document, row_number))
    if not records:
        return [], True, "CSV contained no non-empty employee rows."
    if "employee_id" not in fields and "name" not in fields:
        return records, True, "CSV rows have no recognized employee identifier or name column."
    return records, True, None


def _split_pdf_columns(line):
    return [
        value.strip()
        for value in re.split(r"\t+|\s{2,}|\s*\|\s*", line.strip())
        if value.strip()
    ]


def _parse_pdf(content, document):
    pages = process_pdf(content)["pages"]
    extracted_text = "\n".join(page.page_content for page in pages)
    candidate = bool(
        _is_employee_filename(document["filename"])
        or re.search(r"\bemployee\s+(?:id|name|number)\b", extracted_text, re.I)
    )
    if not candidate:
        return [], False, None

    records = []
    current_fields = None
    labelled = re.compile(
        r"\b(employee\s*(?:id|number)|emp\s*id|staff\s*id|personnel\s*id|"
        r"employee\s*name|full\s*name|name|department|dept|location|office|city|"
        r"employment\s*status|employee\s*status|status)"
        r"\s*[:=]\s*([^,;|\n]+)",
        re.I,
    )
    for page_number, page in enumerate(pages, start=1):
        for line_number, line in enumerate(page.page_content.splitlines(), start=1):
            matches = labelled.findall(line)
            if len(matches) >= 2:
                row = {
                    _normalize_header(key.replace(" ", "_")): value.strip()
                    for key, value in matches
                }
                headers = list(row)
                values = list(row.values())
                fields = _field_map(headers)
                records.append(
                    _record(
                        values,
                        fields,
                        document,
                        f"page {page_number}, line {line_number}",
                    )
                )
                continue

            columns = _split_pdf_columns(line)
            fields = _field_map(columns)
            if (
                ("employee_id" in fields or "name" in fields)
                and ("department" in fields or "location" in fields)
            ):
                current_fields = fields
                continue
            if current_fields and len(columns) >= len(current_fields):
                records.append(
                    _record(
                        columns,
                        current_fields,
                        document,
                        f"page {page_number}, line {line_number}",
                    )
                )

    if not records:
        return [], True, "PDF mentions employee records, but no supported table or labeled rows could be extracted."
    return records, True, None


def _canonical(value):
    return " ".join((value or "").casefold().split())


def _deduplicate(records):
    unique = {}
    missing_identifiers = []
    limitations = []
    identifiers_by_name = {}
    for record in records:
        employee_id = _canonical(record["employee_id"])
        name = _canonical(record["name"])
        if employee_id and name:
            identifiers_by_name.setdefault(name, set()).add(employee_id)

    conflicted_fields = set()
    for record in records:
        employee_id = _canonical(record["employee_id"])
        name = _canonical(record["name"])
        if employee_id:
            key = f"id:{employee_id}"
        elif name:
            matching_ids = identifiers_by_name.get(name, set())
            key = (
                f"id:{next(iter(matching_ids))}"
                if len(matching_ids) == 1
                else f"name:{name}"
            )
            limitations.append(
                f"{record['filename']} has a row without a stable employee ID; name-based matching/deduplication may conflate different employees or fail to match an existing ID, so this is an estimate rather than an exact unique-employee count."
            )
        else:
            missing_identifiers.append(record)
            limitations.append(
                f"{record['filename']} contains an employee row with neither a stable ID nor a name; it cannot be safely counted or deduplicated."
            )
            continue

        previous = unique.get(key)
        if previous is None:
            unique[key] = record.copy()
            continue
        for field in ("department", "location", "status"):
            if (key, field) in conflicted_fields:
                continue
            prior_value = _canonical(previous[field])
            new_value = _canonical(record[field])
            if prior_value and new_value and prior_value != new_value:
                if field == "status":
                    limitations.append(
                        "Conflicting employment-status values were found for a repeated "
                        "employee identifier; current employment could not be verified."
                    )
                else:
                    limitations.append(
                        f"Conflicting {field} values were found for a repeated employee "
                        f"identifier; that employee is excluded from {field} breakdowns."
                    )
                previous[field] = ""
                conflicted_fields.add((key, field))
            elif not prior_value and new_value:
                previous[field] = record[field]

    return list(unique.values()), missing_identifiers, limitations


def aggregate_employee_records(question, documents):
    records = []
    sources = []
    limitations = []
    considered = 0

    for document in documents:
        filename = document["filename"]
        file_type = (
            document.get("file_type")
            or PurePosixPath(filename).suffix.lstrip(".").lower()
        )
        storage_key = document.get("storage_key") or (
            f"documents/{document['document_id']}.{file_type}"
        )
        source = {
            "document_id": document["document_id"],
            "filename": filename,
        }
        try:
            content = get_original_document(storage_key)
            if file_type == "csv":
                found, candidate, issue = _parse_csv(content, source)
            elif file_type == "pdf":
                found, candidate, issue = _parse_pdf(content, source)
            else:
                continue
        except (UnicodeDecodeError, csv.Error, ValueError) as exc:
            if _is_employee_filename(filename):
                candidate = True
                found = []
                issue = f"Could not parse this employee file ({type(exc).__name__})."
            else:
                continue

        if not candidate:
            continue
        considered += 1
        sources.append(source)
        records.extend(found)
        if issue:
            limitations.append(f"{filename}: {issue}")

    unique_records, unidentifiable, identity_notes = _deduplicate(records)
    limitations.extend(identity_notes)
    status_present = any(_canonical(record["status"]) for record in records)
    active_statuses = {"active", "current", "employed", "present"}
    inactive_statuses = {
        "inactive", "terminated", "former", "exited", "resigned", "retired",
        "not active", "not employed",
    }
    included_records = []
    for record in unique_records:
        status = _canonical(record["status"])
        if status in inactive_statuses:
            continue
        if status and status not in active_statuses:
            limitations.append(
                f"{record['filename']} contains an unrecognized employment status; "
                "that record was included because current employment could not be determined."
            )
        included_records.append(record)
    if (
        not status_present
        and re.search(r"\b(present|currently|current)\b", question, re.I)
    ):
        limitations.append(
            "No employment-status field was available; this is a count of listed "
            "employee records, not a verified count of currently employed staff."
        )
    if not sources:
        return {
            "answer": (
                "No authorized employee-record file was found among the selected documents. "
                "Enable document context and select the relevant uploaded employee files."
            ),
            "sources": [],
        }
    if not unique_records and not unidentifiable:
        return {
            "answer": (
                "I could not calculate an employee count from the authorized files because "
                "no structured employee records could be extracted. " + " ".join(limitations)
            ),
            "sources": sources,
        }

    department_question = bool(re.search(r"\bdepartment|dept\b", question, re.I))
    location_question = bool(re.search(r"\blocation|office|city|site\b", question, re.I))
    if department_question or location_question:
        field = "department" if department_question else "location"
        counts = Counter(
            record[field].strip()
            for record in included_records
            if record[field].strip()
        )
        heading = "department" if field == "department" else "location"
        breakdown = (
            "\n".join(f"- {label}: {count}" for label, count in sorted(counts.items()))
            or "No reliable values for that category could be extracted."
        )
        answer = (
            f"Employee count by {heading}, deduplicated across the authorized files:\n{breakdown}"
        )
    else:
        answer = (
            f"I found {len(included_records)} uniquely identifiable employee record(s) "
            f"across {considered} authorized employee file(s), after deduplicating repeated IDs "
            "and identical names where no ID was available."
        )

    if unidentifiable:
        answer += (
            f"\n\n{len(unidentifiable)} additional row(s) had neither a stable ID nor a name "
            "and were excluded; the true total may be higher."
        )
    if limitations:
        answer += "\n\nLimitations:\n" + "\n".join(
            f"- {message}" for message in dict.fromkeys(limitations)
        )
    elif any(not _canonical(record["employee_id"]) for record in records):
        answer += (
            "\n\nLimitation: at least one record lacked a stable employee ID. "
            "Name-based deduplication can merge different employees with the same name, "
            "so treat this as an estimate rather than an exact unique-employee total."
        )

    return {"answer": redact_sensitive_data(answer), "sources": sources}
