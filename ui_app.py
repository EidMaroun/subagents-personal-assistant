import threading
import tkinter as tk
from tkinter import messagebox, scrolledtext, ttk
from uuid import uuid4

from agents.personal_assistant_graph import stream_request


class AssistantUI:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("LangGraph Assistant Studio")
        self.root.geometry("1120x760")

        self.thread_id_var = tk.StringVar(value=str(uuid4()))
        self.status_var = tk.StringVar(value="Idle")

        self._build_theme()
        self._build_layout()

    def _build_theme(self) -> None:
        self.root.configure(bg="#f7f4ed")
        style = ttk.Style(self.root)
        style.theme_use("clam")

        style.configure("Root.TFrame", background="#f7f4ed")
        style.configure("Card.TFrame", background="#fffdf8", relief="flat")
        style.configure("Title.TLabel", background="#f7f4ed", foreground="#173a3b", font=("Georgia", 22, "bold"))
        style.configure("Sub.TLabel", background="#f7f4ed", foreground="#3f5f5f", font=("Segoe UI", 10))
        style.configure("Label.TLabel", background="#fffdf8", foreground="#173a3b", font=("Segoe UI", 10, "bold"))
        style.configure("Run.TButton", font=("Segoe UI", 10, "bold"), padding=8)
        style.configure("Secondary.TButton", font=("Segoe UI", 10), padding=8)

    def _build_layout(self) -> None:
        root_frame = ttk.Frame(self.root, style="Root.TFrame", padding=(18, 14))
        root_frame.pack(fill="both", expand=True)

        ttk.Label(root_frame, text="LangGraph Multi-Agent Workflow", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            root_frame,
            text="Live timeline and streamed agent output for triage, calendar, and email execution",
            style="Sub.TLabel",
        ).pack(anchor="w", pady=(2, 10))

        controls_card = ttk.Frame(root_frame, style="Card.TFrame", padding=12)
        controls_card.pack(fill="x", pady=(0, 10))

        ttk.Label(controls_card, text="Thread ID", style="Label.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Entry(controls_card, textvariable=self.thread_id_var, width=42).grid(row=0, column=1, sticky="w", padx=(8, 10))
        ttk.Button(controls_card, text="New Thread", style="Secondary.TButton", command=self._new_thread).grid(row=0, column=2, sticky="w")

        ttk.Label(controls_card, text="Request", style="Label.TLabel").grid(row=1, column=0, sticky="nw", pady=(10, 0))
        self.request_input = scrolledtext.ScrolledText(
            controls_card,
            height=4,
            width=102,
            font=("Segoe UI", 10),
            wrap="word",
            bd=1,
            relief="solid",
            bg="#fffdf8",
            fg="#1c2d2e",
            insertbackground="#1c2d2e",
        )
        self.request_input.grid(row=1, column=1, columnspan=3, sticky="we", pady=(10, 0))
        self.request_input.insert(
            "1.0",
            "Schedule an in-person team sync at Hamra, Beirut next Tuesday at 2pm for 1 hour with marouneid130@gmail.com, "
            "sara@example.com and noha@example.com, then email them with subject 'Team Sync Confirmed'.",
        )

        run_row = ttk.Frame(controls_card, style="Card.TFrame")
        run_row.grid(row=2, column=0, columnspan=4, sticky="w", pady=(10, 0))

        self.run_button = ttk.Button(run_row, text="Run Workflow", style="Run.TButton", command=self.run_workflow)
        self.run_button.pack(side="left")
        ttk.Label(run_row, textvariable=self.status_var, style="Sub.TLabel").pack(side="left", padx=12)

        body = ttk.Frame(root_frame, style="Root.TFrame")
        body.pack(fill="both", expand=True)

        timeline_card = ttk.Frame(body, style="Card.TFrame", padding=10)
        timeline_card.pack(side="left", fill="y", padx=(0, 10))
        ttk.Label(timeline_card, text="Execution Timeline", style="Label.TLabel").pack(anchor="w")
        self.timeline = tk.Listbox(
            timeline_card,
            width=46,
            height=30,
            font=("Consolas", 10),
            bg="#fffdf8",
            fg="#173a3b",
            selectbackground="#1f6f78",
            borderwidth=1,
            relief="solid",
            activestyle="none",
        )
        self.timeline.pack(fill="y", expand=True, pady=(8, 0))

        log_card = ttk.Frame(body, style="Card.TFrame", padding=10)
        log_card.pack(side="left", fill="both", expand=True)
        ttk.Label(log_card, text="Live Stream", style="Label.TLabel").pack(anchor="w")
        self.log = scrolledtext.ScrolledText(
            log_card,
            font=("Consolas", 10),
            wrap="word",
            bg="#0f1720",
            fg="#d2f4e8",
            insertbackground="#d2f4e8",
            borderwidth=1,
            relief="solid",
        )
        self.log.pack(fill="both", expand=True, pady=(8, 0))

    def _new_thread(self) -> None:
        self.thread_id_var.set(str(uuid4()))

    def _append_log(self, text: str) -> None:
        self.log.insert("end", text + "\n")
        self.log.see("end")

    def _push_timeline(self, text: str) -> None:
        self.timeline.insert("end", text)
        self.timeline.see("end")

    def run_workflow(self) -> None:
        request = self.request_input.get("1.0", "end").strip()
        thread_id = self.thread_id_var.get().strip()

        if not request:
            messagebox.showerror("Missing request", "Please enter a request.")
            return
        if not thread_id:
            messagebox.showerror("Missing thread id", "Please provide a thread id.")
            return

        self.run_button.configure(state="disabled")
        self.timeline.delete(0, "end")
        self.log.delete("1.0", "end")
        self.status_var.set("Running workflow...")

        self._append_log(f"Thread: {thread_id}")
        self._append_log(f"Request: {request}")
        self._append_log("-" * 80)

        def worker() -> None:
            try:
                for event in stream_request(request, thread_id=thread_id):
                    if event["type"] == "node":
                        node = event["node"]
                        state = event["state"]
                        payload = event.get("payload", {})
                        ts = state.execution_trace[-1]["timestamp"] if state.execution_trace else ""

                        self.root.after(0, lambda n=node, t=ts: self._push_timeline(f"{t} | {n}"))
                        self.root.after(0, lambda n=node: self._append_log(f"[{n.upper()}]"))

                        stream_lines = (
                            payload.get("travel_stream", [])
                            + payload.get("calendar_stream", [])
                            + payload.get("email_stream", [])
                        )
                        if stream_lines:
                            for line in stream_lines:
                                self.root.after(0, lambda l=line: self._append_log(f"  {l}"))
                        else:
                            self.root.after(0, lambda: self._append_log("  step completed"))

                        if node == "travel":
                            feasible = state.travel_feasible
                            travel_status = "unknown" if feasible is None else ("feasible" if feasible else "not feasible")
                            self.root.after(0, lambda s=travel_status: self._append_log(f"  decision: travel is {s}"))

                    elif event["type"] == "final":
                        state = event["state"]
                        self.root.after(0, lambda: self._append_log("\n=== FINAL RESPONSE ==="))
                        self.root.after(0, lambda t=state.final_response or "": self._append_log(t))
                        if state.errors:
                            self.root.after(0, lambda: self._append_log("\n=== NOTES ==="))
                            for err in state.errors:
                                self.root.after(0, lambda e=err: self._append_log(f"- {e}"))

            except Exception as exc:  # noqa: BLE001
                self.root.after(0, lambda: messagebox.showerror("Workflow error", str(exc)))
            finally:
                self.root.after(0, lambda: self.run_button.configure(state="normal"))
                self.root.after(0, lambda: self.status_var.set("Idle"))

        threading.Thread(target=worker, daemon=True).start()


if __name__ == "__main__":
    root = tk.Tk()
    AssistantUI(root)
    root.mainloop()
