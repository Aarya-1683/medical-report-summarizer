# summarizer_app.py
import threading
import queue
import tkinter as tk
from tkinter import ttk, messagebox
import re

# Transformers
from transformers import pipeline

# Configuration
MODEL_NAME = "t5-small"   # fast & small
DEVICE = -1               # -1 => CPU
MAX_LEN = 150
MIN_LEN = 45

class SummarizerApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Quick Summarizer")
        self.geometry("900x700")
        self.minsize(760, 560)
        self._center_window()

        # State
        self.summarizer = None
        self.model_loading = True
        self.task_queue = queue.Queue()

        # Build UI (different style than your hospital app)
        self._build_ui()

        # Load model in background
        threading.Thread(target=self._load_model, daemon=True).start()

        # Poll queue for results
        self.after(200, self._poll_queue)

    def _center_window(self):
        self.update_idletasks()
        w = self.winfo_width()
        h = self.winfo_height()
        ws = self.winfo_screenwidth()
        hs = self.winfo_screenheight()
        x = (ws // 2) - (900 // 2)
        y = (hs // 2) - (700 // 2)
        self.geometry(f"+{x}+{y}")

    def _build_ui(self):
        # Top info bar
        top = ttk.Frame(self, padding=(12, 10))
        top.pack(fill="x")
        title = ttk.Label(top, text="Quick Summarizer", font=("Segoe UI", 18, "bold"))
        title.pack(side="left")
        self.status_lbl = ttk.Label(top, text="Model: loading...", foreground="orange")
        self.status_lbl.pack(side="right")

        # Main content frame
        main = ttk.Frame(self, padding=12)
        main.pack(fill="both", expand=True)

        # Input label + textbox
        in_label = ttk.Label(main, text="Paste medical or any text below (max ~4000 chars):", font=("Segoe UI", 11))
        in_label.pack(anchor="w", pady=(6, 4))
        self.input_text = tk.Text(main, wrap="word", height=12, font=("Segoe UI", 11))
        self.input_text.pack(fill="both", expand=False, pady=(0, 12))

        # Controls row
        controls = ttk.Frame(main)
        controls.pack(fill="x", pady=(0, 10))
        self.model_var = tk.StringVar(value="T5-small (fast)")
        ttk.Label(controls, text="Model:").pack(side="left", padx=(0,6))
        self.model_display = ttk.Label(controls, textvariable=self.model_var)
        self.model_display.pack(side="left")
        ttk.Button(controls, text="Summarize", command=self.on_summarize).pack(side="right")

        # Output label + textbox
        out_label = ttk.Label(main, text="Summary (3-5 short sentences, grade-8 reading level):", font=("Segoe UI", 11))
        out_label.pack(anchor="w", pady=(6,4))
        self.output_text = tk.Text(main, wrap="word", height=10, font=("Segoe UI", 11))
        self.output_text.pack(fill="both", expand=True, pady=(0,12))

        # Footer small help
        footer = ttk.Frame(self, padding=(12,8))
        footer.pack(fill="x")
        ttk.Label(footer, text="Model loads in background. The first summarization may be slightly slower.").pack(side="left")
        ttk.Button(footer, text="Clear", command=self._clear_all).pack(side="right")

    def _clear_all(self):
        self.input_text.delete("1.0", "end")
        self.output_text.delete("1.0", "end")

    def _load_model(self):
        try:
            self._set_status("Model: loading...", "orange")
            # load summarization pipeline (CPU)
            self.summarizer = pipeline("summarization", model=MODEL_NAME, device=DEVICE)
            self.model_loading = False
            self._set_status("Model ready (T5-small)", "green")
        except Exception as e:
            self.summarizer = None
            self.model_loading = False
            self._set_status("Model failed to load", "red")
            print("Model load error:", e)

    def _set_status(self, text, color="black"):
        # called from background thread sometimes; schedule on main thread
        def _update():
            self.status_lbl.config(text=text, foreground=color)
            self.model_var.set("T5-small (fast)" if not self.model_loading and self.summarizer else "Unavailable")
        self.after(0, _update)

    def on_summarize(self):
        if self.model_loading:
            messagebox.showinfo("Please wait", "The model is still loading. Try again in a few seconds.")
            return
        if not self.summarizer:
            messagebox.showerror("Unavailable", "Summarizer model is not available.")
            return

        text = self.input_text.get("1.0", "end").strip()
        if not text:
            messagebox.showerror("Input required", "Please paste text to summarize.")
            return

        # Pre-limit text to avoid extreme generation times
        if len(text) > 4000:
            text = text[:4000]

        # Prepare an instruction prompt to bias to grade 8 and 3-5 sentences
        prompt = "summarize in 3 to 5 short sentences at an 8th grade reading level: " + text

        # Disable Summarize button UI-wise while processing
        self._set_status("Summarizing...", "orange")
        threading.Thread(target=self._summarize_thread, args=(prompt,), daemon=True).start()

    def _summarize_thread(self, prompt):
        try:
            # call model
            out = self.summarizer(prompt, max_length=MAX_LEN, min_length=MIN_LEN, do_sample=False)
            summary = out[0].get("summary_text", "").strip()
            # post-process: ensure 3-5 sentences
            final = self._enforce_sentence_count(summary, min_s=3, max_s=5)
        except Exception as e:
            final = f"[Summarization failed]: {e}"
        # put result into queue to be read by main thread
        self.task_queue.put(final)

    def _poll_queue(self):
        try:
            item = self.task_queue.get_nowait()
        except queue.Empty:
            item = None
        if item is not None:
            # update output text
            self.output_text.delete("1.0", "end")
            self.output_text.insert("1.0", item)
            self._set_status("Model ready", "green")
        self.after(200, self._poll_queue)

    def _enforce_sentence_count(self, text, min_s=3, max_s=5):
        # split into sentences
        parts = re.split(r'(?<=[.!?])\s+', text.strip())
        sentences = [p.strip() for p in parts if p.strip()]
        if len(sentences) >= min_s:
            # take up to max_s
            return " ".join(sentences[:max_s])
        # if too short, attempt to break by commas into shorter sentences
        if len(sentences) < min_s:
            # split by commas and rebuild
            clauses = [c.strip() for c in re.split(r',\s*', text) if c.strip()]
            # join clauses into short sentences (naive)
            rebuilt = []
            buf = ""
            for c in clauses:
                if len(rebuilt) >= max_s:
                    break
                if len(buf) + len(c) < 120:
                    buf = (buf + " " + c).strip()
                else:
                    if buf:
                        rebuilt.append(buf.strip())
                    buf = c
            if buf:
                rebuilt.append(buf.strip())
            if len(rebuilt) >= min_s:
                return " ".join(rebuilt[:max_s])
        # fallback: return original text (trimmed)
        return text

if __name__ == "__main__":
    app = SummarizerApp()
    app.mainloop()

