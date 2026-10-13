import { useEffect, useState } from "react";
import "./styles/index.css";

const API_BASE_URL = "http://localhost:8003";

function App() {
  const [documents, setDocuments] = useState([]);
  const [selectedDocuments, setSelectedDocuments] = useState([]);
  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState("");
  const [loadingDocuments, setLoadingDocuments] = useState(true);
  const [sending, setSending] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    loadDocuments();
  }, []);

  async function loadDocuments() {
    try {
      setLoadingDocuments(true);

      const response = await fetch(`${API_BASE_URL}/documents`);

      if (!response.ok) {
        throw new Error("Failed to load documents");
      }

      const data = await response.json();

      setDocuments(data.documents || []);
    } catch (err) {
      console.error(err);
      setError("Unable to load documents.");
    } finally {
      setLoadingDocuments(false);
    }
  }

  function toggleDocument(documentId) {
    setSelectedDocuments((current) => {
      if (current.includes(documentId)) {
        return current.filter((id) => id !== documentId);
      }

      return [...current, documentId];
    });
  }

  function newChat() {
    setMessages([]);
    setQuestion("");
    setError("");
  }

  async function sendMessage() {
    const trimmedQuestion = question.trim();

    if (!trimmedQuestion) {
      return;
    }

    if (selectedDocuments.length === 0) {
      setError("Please select at least one document.");
      return;
    }

    if (sending) {
      return;
    }

    setError("");

    const userMessage = {
      role: "user",
      content: trimmedQuestion,
    };

    setMessages((current) => [...current, userMessage]);

    setQuestion("");
    setSending(true);

    try {
      const response = await fetch(`${API_BASE_URL}/chat`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          question: trimmedQuestion,
          document_ids: selectedDocuments,
        }),
      });

      if (!response.ok) {
        throw new Error("Chat request failed");
      }

      const data = await response.json();

      const assistantMessage = {
        role: "assistant",
        content: data.answer || "No answer was returned.",
        sources: data.sources || [],
      };

      setMessages((current) => [...current, assistantMessage]);
    } catch (err) {
      console.error(err);

      setError("Unable to get a response from the server.");
    } finally {
      setSending(false);
    }
  }

  function handleKeyDown(event) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      sendMessage();
    }
  }

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">D</div>

          <div>
            <h1>Document AI</h1>
            <p>Company Assistant</p>
          </div>
        </div>

        <button className="new-chat-button" onClick={newChat}>
          + New Chat
        </button>

        <div className="sidebar-section">
          <div className="section-header">
            <span>Documents</span>

            <span className="document-count">
              {selectedDocuments.length}
            </span>
          </div>

          {loadingDocuments ? (
            <div className="sidebar-loading">
              Loading documents...
            </div>
          ) : documents.length === 0 ? (
            <div className="sidebar-loading">
              No documents found.
            </div>
          ) : (
            <div className="document-list">
              {documents.map((document) => (
                <label
                  key={document.document_id}
                  className="document-item"
                >
                  <input
                    type="checkbox"
                    checked={selectedDocuments.includes(
                      document.document_id
                    )}
                    onChange={() =>
                      toggleDocument(document.document_id)
                    }
                  />

                  <div className="document-info">
                    <span className="document-name">
                      {document.filename}
                    </span>

                    <span className="document-id">
                      {document.document_id.slice(0, 8)}...
                    </span>
                  </div>
                </label>
              ))}
            </div>
          )}
        </div>

        <div className="sidebar-footer">
          <span>RAG Assistant</span>
          <span>Connected</span>
        </div>
      </aside>

      <main className="main">
        <header className="topbar">
          <div>
            <h2>Document Assistant</h2>

            <p>
              Ask questions about your selected documents
            </p>
          </div>

          <div className="status">
            <span className="status-dot"></span>
            Backend connected
          </div>
        </header>

        <section className="chat-area">
          {messages.length === 0 ? (
            <div className="welcome">
              <div className="welcome-icon">D</div>

              <h2>How can I help?</h2>

              <p>
                Select one or more documents from the sidebar
                and ask a question about their contents.
              </p>

              <div className="example-grid">
                <button
                  onClick={() =>
                    setQuestion(
                      "Explain the main concepts in this document."
                    )
                  }
                >
                  Explain the main concepts
                </button>

                <button
                  onClick={() =>
                    setQuestion(
                      "Summarize the important information in this document."
                    )
                  }
                >
                  Summarize the document
                </button>

                <button
                  onClick={() =>
                    setQuestion(
                      "Explain the working principle described in the document."
                    )
                  }
                >
                  Explain the working principle
                </button>

                <button
                  onClick={() =>
                    setQuestion(
                      "What are the important points I should remember?"
                    )
                  }
                >
                  Important points
                </button>
              </div>
            </div>
          ) : (
            <div className="messages">
              {messages.map((message, index) => (
                <div
                  key={index}
                  className={`message-row ${message.role}`}
                >
                  <div className="avatar">
                    {message.role === "user" ? "U" : "D"}
                  </div>

                  <div className="message-content">
                    <div className="message-role">
                      {message.role === "user"
                        ? "You"
                        : "Document AI"}
                    </div>

                    <div className="message-text">
                      {message.content
                        .split("\n")
                        .map((line, lineIndex) => (
                          <p key={lineIndex}>
                            {line || "\u00A0"}
                          </p>
                        ))}
                    </div>

                    {message.sources &&
                      message.sources.length > 0 && (
                        <div className="sources">
                          <div className="sources-title">
                            Sources
                          </div>

                          {message.sources.map(
                            (source, sourceIndex) => (
                              <div
                                className="source"
                                key={`${source.document_id}-${source.chunk_id}-${sourceIndex}`}
                              >
                                <span className="source-number">
                                  {sourceIndex + 1}
                                </span>

                                <div>
                                  <div className="source-name">
                                    {source.filename ||
                                      "Unknown document"}
                                  </div>

                                  <div className="source-score">
                                    Relevance:{" "}
                                    {source.score
                                      ? source.score.toFixed(3)
                                      : "N/A"}
                                  </div>
                                </div>
                              </div>
                            )
                          )}
                        </div>
                      )}
                  </div>
                </div>
              ))}

              {sending && (
                <div className="message-row assistant">
                  <div className="avatar">D</div>

                  <div className="message-content">
                    <div className="message-role">
                      Document AI
                    </div>

                    <div className="typing">
                      <span></span>
                      <span></span>
                      <span></span>
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}
        </section>

        {error && (
          <div className="error-message">
            {error}
          </div>
        )}

        <div className="input-wrapper">
          <div className="selected-info">
            {selectedDocuments.length === 0
              ? "No documents selected"
              : `${selectedDocuments.length} document${
                  selectedDocuments.length > 1 ? "s" : ""
                } selected`}
          </div>

          <div className="input-container">
            <textarea
              value={question}
              onChange={(event) =>
                setQuestion(event.target.value)
              }
              onKeyDown={handleKeyDown}
              placeholder="Ask a question about your documents..."
              rows={1}
              disabled={sending}
            />

            <button
              className="send-button"
              onClick={sendMessage}
              disabled={
                sending ||
                !question.trim() ||
                selectedDocuments.length === 0
              }
            >
              {sending ? "..." : "Send"}
            </button>
          </div>

          <div className="input-hint">
            Press Enter to send · Shift + Enter for a new line
          </div>
        </div>
      </main>
    </div>
  );
}

export default App;