import { useState } from "react";

export default function App() {
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState("");
  const [loading, setLoading] = useState(false);

  async function askQuestion() {
    if (!question.trim()) return;
    setLoading(true);
    setAnswer("");
    try {
      const res = await fetch("http://localhost:8000/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question }),
      });
      const data = await res.json();
      setAnswer(data.answer);
    } catch {
      setAnswer("Error: Could not reach the API. Make sure the backend is running.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div style={styles.container}>
      <h1 style={styles.title}>Chat with Aman's Resume</h1>
      <div style={styles.inputRow}>
        <input
          style={styles.input}
          type="text"
          placeholder="Ask something about the resume..."
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && askQuestion()}
        />
        <button style={styles.button} onClick={askQuestion} disabled={loading}>
          {loading ? "..." : "Ask"}
        </button>
      </div>
      {answer && (
        <div style={styles.answer}>
          <p>{answer}</p>
        </div>
      )}
    </div>
  );
}

const styles = {
  container: {
    maxWidth: 700,
    margin: "80px auto",
    fontFamily: "sans-serif",
    padding: "0 20px",
  },
  title: {
    fontSize: 24,
    marginBottom: 24,
    color: "#1a1a1a",
  },
  inputRow: {
    display: "flex",
    gap: 10,
  },
  input: {
    flex: 1,
    padding: "10px 14px",
    fontSize: 16,
    border: "1px solid #ccc",
    borderRadius: 8,
    outline: "none",
  },
  button: {
    padding: "10px 20px",
    fontSize: 16,
    backgroundColor: "#4f46e5",
    color: "white",
    border: "none",
    borderRadius: 8,
    cursor: "pointer",
  },
  answer: {
    marginTop: 24,
    padding: 20,
    backgroundColor: "#f9f9f9",
    borderRadius: 8,
    border: "1px solid #e5e5e5",
    lineHeight: 1.6,
    color: "#333",
  },
};
