import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App.jsx";
import "./styles.css";

// A bug anywhere in the render (a null field, an unexpected API shape) would
// otherwise take down the whole tree to a blank white page with no
// indication why. This at least gives the user something to act on instead
// of a blank screen, and keeps the error visible in the console for
// debugging.
class ErrorBoundary extends React.Component {
  state = { error: null };
  static getDerivedStateFromError(error) { return { error }; }
  componentDidCatch(error, info) { console.error(error, info); }
  render() {
    if (!this.state.error) return this.props.children;
    return <main style={{ padding: 40, fontFamily: "sans-serif" }}>
      <h1>Something went wrong</h1>
      <p>{this.state.error.message}</p>
      <button onClick={() => { this.setState({ error: null }); window.location.reload(); }}>Reload</button>
    </main>;
  }
}

ReactDOM.createRoot(document.getElementById("root")).render(<React.StrictMode><ErrorBoundary><App /></ErrorBoundary></React.StrictMode>);
