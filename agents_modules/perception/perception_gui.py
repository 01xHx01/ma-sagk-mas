"""
@File: perception_gui$.py
@Author: 10045
@Date: 2025/6/26
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import tkinter as tk
from tkinter import ttk, simpledialog, messagebox
import uuid
import datetime
import json

# ========== Internal Application Modules ==========
from agents_modules.memory.memory_item import MemoryItem

# ===================================================================
#                              UTILS & TYPES
# ===================================================================
def dispatch_memory_item(memory_item: MemoryItem):
    print("[Agent Dispatch]", memory_item.to_summary_line())

# ===================================================================
#                             CLASS: PerceptionGUI
# ===================================================================
class PerceptionGUI:
    def __init__(self, percept, root):
        self.percept = percept
        self.root = root
        self.root.title("Perception Input GUI")

        self.mode_var = tk.StringVar(value="user_input")
        self.priority_var = tk.StringVar(value="Medium")
        self.task_history = []  # Stores (task_id, summary, MemoryItem)
        self.current_task_id = None

        self.text_input = tk.Text(root, height=6, width=60)
        self.output = tk.Text(root, height=10, width=60, state="disabled")
        self.task_table = ttk.Treeview(root, columns=("Task ID", "Summary"), show="headings", height=5)

        self.build_interface()

    def build_interface(self):
        ttk.Label(
            self.root,
            text="Select Input Type:"
        ).pack(pady=(10, 0))
        modes = ["user_input", "feedback", "self_state", "tool_result"]
        mode_menu = ttk.OptionMenu(
            self.root,
            self.mode_var,
            self.mode_var.get(),
            *modes
        )
        mode_menu.pack(pady=(0, 10))

        ttk.Label(
            self.root,
            text="Select Priority:"
        ).pack()
        priority_menu = ttk.OptionMenu(
            self.root,
            self.priority_var,
            self.priority_var.get(),
            "High", "Medium", "Low"
        )
        priority_menu.pack(pady=(0, 10))

        ttk.Label(
            self.root,
            text="Enter your message:"
        ).pack()
        self.text_input.pack(padx=10)

        action_frame = ttk.Frame(self.root)
        action_frame.pack(pady=10)

        new_task_btn = ttk.Button(
            action_frame,
            text="Start New Task",
            command=self.create_new_task
        )
        new_task_btn.grid(row=0, column=0, padx=5)

        submit_btn = ttk.Button(
            action_frame,
            text="Submit",
            command=self.process_input
        )
        submit_btn.grid(row=0, column=1, padx=5)

        detail_btn = ttk.Button(
            action_frame,
            text="View Task Detail",
            command=self.show_task_detail
        )
        detail_btn.grid(row=0, column=2, padx=5)

        run_btn = ttk.Button(
            action_frame,
            text="Run Agent",
            command=self.run_agent_from_input
        )
        run_btn.grid(row=0, column=3, padx=5)

        ttk.Label(
            self.root,
            text="Task History:"
        ).pack()
        self.task_table.heading("Task ID", text="Task ID")
        self.task_table.heading("Summary", text="Summary")
        self.task_table.pack(padx=10, pady=(0, 10))

        ttk.Label(self.root, text="Output:").pack()
        self.output.pack(padx=10, pady=(0, 10))

    def run_agent_from_input(self):
        text = self.text_input.get("1.0", "end").strip()
        if not text:
            return
        if hasattr(self, "run_agent_callback"):
            result = self.run_agent_callback(text)
            self.output.config(state="normal")
            self.output.insert("end", f"[AGENT RUN]\n{result}\n")
            self.output.config(state="disabled")

    def create_new_task(self):
        text = self.text_input.get("1.0", "end").strip()
        priority = self.priority_var.get()

        if not text:
            messagebox.showwarning(
                "Empty Input",
                "Please enter task description before creating a task."
            )
            return

        task_id = str(uuid.uuid4())
        self.current_task_id = task_id
        percept_input ={
            "input": text,
            "priority": priority,
        }

        perception_result = self.percept(percept_input)
        if "events" not in perception_result or not perception_result["events"]:
            messagebox.showerror("Perception Error", "Perception module did not return any events.")
            return
        memory_item = perception_result["events"][0]
        memory_item.task_id = task_id

        self.task_history.append((task_id, memory_item.content, memory_item))
        self.task_table.insert(
            "",
            "end",
            values=(task_id, memory_item.content)
        )

        self.output.config(state="normal")
        self.output.insert(
            "end",
            f"[NEW TASK] [{datetime.datetime.now().isoformat()}] [{task_id}] {memory_item.to_summary_line()}\n"
        )
        self.output.config(state="disabled")
        self.text_input.delete("1.0", "end")

        dispatch_memory_item(memory_item)

    def ask_task_selection(self):
        if not self.task_history:
            messagebox.showerror("No tasks", "No tasks exist to select from.")
            return None
        choices = [f"{i+1}. {tid}" for i, (tid, _, _) in enumerate(self.task_history)]
        choice_str = "\n".join(choices)
        selected = simpledialog.askinteger("Select Task ID", f"Choose task index:\n{choice_str}")
        if selected and 0 < selected <= len(self.task_history):
            return self.task_history[selected - 1][0]
        return None

    def process_input(self):
        text = self.text_input.get("1.0", "end").strip()
        mode = self.mode_var.get()
        priority = self.priority_var.get()

        if not text:
            return

        task_id = self.ask_task_selection()
        if not task_id:
            return

        perception_input = {
            "input": text,
            "priority": priority
        }
        perception_result = self.percept(perception_input)
        memory_item = perception_result["events"][0]
        memory_item.task_id = task_id
        memory_item.meta["priority"] = priority

        # Update summary in task history if this is a feedback or update
        for i, (tid, summary, mem) in enumerate(self.task_history):
            if tid == task_id:
                if mode == "feedback":
                    self.task_history[i] = (tid, f"{summary} + feedback", mem)
                elif mode == "user_input":
                    self.task_history[i] = (tid, f"{summary} + input", mem)
                break

        # Update task table display
        for row in self.task_table.get_children():
            values = self.task_table.item(row, "values")
            if values[0] == task_id:
                updated_summary = next((s for tid, s, _ in self.task_history if tid == task_id), values[1])
                self.task_table.item(row, values=(task_id, updated_summary))
                break

        self.output.config(state="normal")
        self.output.insert("end", f"[{datetime.datetime.now().isoformat()}] [{task_id}] {memory_item.to_summary_line()}\n")
        self.output.config(state="disabled")
        self.text_input.delete("1.0", "end")

        dispatch_memory_item(memory_item)

    def show_task_detail(self):
        selected_item = self.task_table.focus()
        if not selected_item:
            messagebox.showinfo("No selection", "Please select a task in the table first.")
            return

        values = self.task_table.item(selected_item, "values")
        task_id = values[0]

        for tid, summary, mem in self.task_history:
            if tid == task_id:
                detail_window = tk.Toplevel(self.root)
                detail_window.title(f"Details for Task {task_id}")

                text_area = tk.Text(detail_window, width=80, height=30)
                text_area.pack(padx=10, pady=10)
                text_area.insert("1.0", json.dumps(mem.model_dump(), indent=2))
                text_area.config(state="disabled")
                break
