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
import json
import uuid
import datetime
import time
import asyncio
import threading
import tkinter as tk
import pystray
import matplotlib.pyplot as plt
from tkinter import ttk, simpledialog, messagebox, filedialog
from typing import Optional
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from concurrent.futures import CancelledError
from PIL import Image, ImageDraw

# ========== Internal Application Modules ==========
from src.schemas.memory_item import MemoryItem, MsgRole

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
import logging
logger = logging.getLogger(__name__)

# ===================================================================
#                              UTILS & TYPES
# ===================================================================

PROFILE_DELTA_TEMPLATE = {
    "basic": {
        "name": "Basic",
        "role": "CentralAI",
        "capabilities": ["adjust_speed", "calibrate_motor"],
        "description": "Central orchestrator agent that coordinates maintenance actions.",
    },
    "psych": {
        "cooperation": "cooperative",          # cooperative / competitive / self_interested
        "risk_tolerance": "medium",            # low / medium / high
        "exploration_rate": 0.5,                # 0.0 – 1.0
        "communication": "concise"             # verbose / concise / formal / friendly
    },
    "relations": {
        "supervisor": "",
        "peer_agents": [""]
    }
}

def dispatch_memory_item(
        memory_item: MemoryItem,
        input_queue=None,
        loop=None
):
    logger.info("[dispatch_memory_item] Dispatching memory item: %s", memory_item.to_summary_line())

    if input_queue and loop:
        try:
            asyncio.run_coroutine_threadsafe(
                input_queue.put({"memory_item": memory_item}),
                loop
            )
            logger.info("[dispatch_memory_item] Task submitted to agent queue ✅")
        except RuntimeError as e:
            logger.error("[dispatch_memory_item] Error dispatching task: %s", e)

# ===================================================================
#                             CLASS: PerceptionGUI
# ===================================================================
class PerceptionGUI:
    def __init__(self, perception_module, root_window):
        self.text_input = None
        self.thought_display = None
        self.decision_display = None
        self.perception = perception_module
        self.root = root_window
        self.root.title("Perception Input GUI")

        self.task_records = {}

        self.search_var = tk.StringVar()
        self.filter_priority_var = tk.StringVar(value="All")

        self.content_type_var = tk.StringVar(value="user_input")
        self.message_role_var = tk.StringVar(value=MsgRole.TASK.value)
        self.priority_var = tk.StringVar(value="Medium")

        self.message_role_var.trace_add("write", self.on_msg_role_change)

        self.build_ui()
        self.apply_dark_theme()
        self._poll_reviews = True
        threading.Thread(target=self._poll_review_requests, daemon=True).start()

        if pystray:
            threading.Thread(target=self.create_tray_icon, daemon=True).start()

    def _poll_review_requests(self):
        while self._poll_reviews:
            try:
                payload = asyncio.run(self.perception.review_queue.get())
                self.root.after(0, lambda p=payload: self._open_review_dialog(p))
            except Exception as e:
                logger.error("Review poll error: %s", e)
                time.sleep(0.5)

    def _open_review_dialog(self, payload: dict):
        win = tk.Toplevel(self.root)
        win.title(f"Human Review – {payload['id']}")
        txt = tk.Text(win, width=100, height=30)
        txt.pack(fill="both", expand=True)
        txt.insert("1.0", json.dumps(payload["raw"], indent=2))

        def approve():
            try:
                edited = json.loads(txt.get("1.0", "end"))
            except json.JSONDecodeError:
                messagebox.showerror("JSON Error", "Please provide valid JSON.")
                return
            decision = edited
            self.perception.resolve_review(payload["id"], decision)
            self.log_output(f"[HUMAN REVIEW] approved {payload['id']}", target="human_review")
            win.destroy()

        def reject():
            self.perception.resolve_review(payload["id"], payload["raw"])  # 或者给 agent 一个拒绝标志
            self.log_output(f"[HUMAN REVIEW] rejected {payload['id']}, fallback raw", target="human_review")
            win.destroy()

        ttk.Button(win, text="Approve & Send", command=approve).pack(side="left", padx=5, pady=5)
        ttk.Button(win, text="Reject", command=reject).pack(side="right", padx=5, pady=5)

    def build_ui(self):
        # ---------- Window and grid ----------
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        win_w = int(screen_width * 0.8)
        win_h = int(screen_height * 0.8)
        self.root.geometry(f"{win_w}x{win_h}")

        for col in range(4):
            self.root.columnconfigure(col, weight=1)

        self.root.rowconfigure(2, weight=1)
        self.root.rowconfigure(3, weight=0, minsize=45)
        self.root.rowconfigure(7, weight=1)
        self.root.rowconfigure(10, weight=1)

        # ---------- Menu ----------
        ttk.Label(self.root, text="Message Role:").grid(row=0, column=0, sticky="w", padx=5, pady=5)
        ttk.OptionMenu(
            self.root,
            self.message_role_var,
            self.message_role_var.get(),
            *[role.value for role in MsgRole]
        ).grid(row=0, column=1, sticky="ew", padx=5, pady=5)

        ttk.Label(self.root, text="Content Type:").grid(row=0, column=2, sticky="w", padx=5, pady=5)
        content_opts = ["user_input", "feedback", "sensor_event", "agent_msg", "free_text"]
        ttk.OptionMenu(self.root, self.content_type_var, self.content_type_var.get(), *content_opts
                       ).grid(row=0, column=3, sticky="ew", padx=5, pady=5)

        ttk.Label(self.root, text="Priority:").grid(row=1, column=0, sticky="w", padx=5, pady=5)
        ttk.OptionMenu(self.root, self.priority_var, self.priority_var.get(), "High", "Medium", "Low"
                       ).grid(row=1, column=1, sticky="ew", padx=5, pady=5)

        # ---------- Input ----------
        ttk.Label(self.root, text="Message:").grid(row=2, column=0, sticky="nw", padx=5, pady=5)
        self.text_input = tk.Text(self.root, height=20, width=100)
        self.text_input.grid(row=2, column=1, columnspan=3, sticky="nsew", padx=5, pady=5)

        # ---------- Button ----------
        button_frame = ttk.Frame(self.root)
        button_frame.grid(row=3, column=0, columnspan=4, pady=5, sticky="ew")

        ttk.Button(button_frame, text="Start New Task", command=self.start_new_task).grid(row=0, column=0, padx=5)
        ttk.Button(button_frame, text="Submit", command=self.submit_input).grid(row=0, column=1, padx=5)
        ttk.Button(button_frame, text="View Detail", command=self.view_task_detail).grid(row=0, column=2, padx=5)
        ttk.Button(button_frame, text="Delete Selected", command=self.delete_selected_tasks).grid(row=0, column=3,
                                                                                                  padx=5)
        ttk.Button(button_frame, text="Export Selected", command=self.export_selected_tasks).grid(row=0, column=4,
                                                                                                  padx=5)
        ttk.Button(button_frame, text="Show Stats", command=self.show_stats).grid(row=0, column=5, padx=5)
        ttk.Button(button_frame, text="Stop Agent", command=self.stop_agent).grid(row=0, column=6, padx=5)

        for i in range(7):
            button_frame.columnconfigure(i, weight=1)

        ttk.Separator(self.root, orient="horizontal").grid(row=4, column=0, columnspan=4, sticky="ew", pady=5)

        # ---------- Filter ----------
        ttk.Label(self.root, text="Search / Keyword:").grid(row=5, column=0, sticky="w", padx=5, pady=5)
        ttk.Entry(self.root, textvariable=self.search_var).grid(row=5, column=1, sticky="ew", padx=5, pady=5)
        ttk.Label(self.root, text="Filter Priority:").grid(row=5, column=2, sticky="w", padx=5, pady=5)
        ttk.OptionMenu(self.root, self.filter_priority_var, "All", "All", "High", "Medium", "Low"
                       ).grid(row=5, column=3, sticky="ew", padx=5, pady=5)
        ttk.Button(self.root, text="Apply Filter", command=self.apply_filter
                   ).grid(row=6, column=0, columnspan=4, pady=5)

        # ---------- Task ----------
        self.task_table_frame = ttk.Frame(self.root)
        self.task_table_frame.grid(row=7, column=0, columnspan=4, sticky="nsew", padx=5, pady=5)

        self.task_table = ttk.Treeview(
            self.task_table_frame,
            columns=("Task ID", "Summary", "Priority", "Timestamp"),
            show="headings", selectmode="extended", height=10
        )
        for col, title in enumerate(("Task ID", "Summary", "Priority", "Timestamp")):
            self.task_table.heading(title, text=title, command=lambda c=title: self.sort_table(c))
        self.task_table.pack(side="left", fill="both", expand=True)

        scrollbar_y = ttk.Scrollbar(self.task_table_frame, orient="vertical", command=self.task_table.yview)
        scrollbar_x = ttk.Scrollbar(self.task_table_frame, orient="horizontal", command=self.task_table.xview)
        scrollbar_y.pack(side="right", fill="y")
        scrollbar_x.pack(side="bottom", fill="x")
        self.task_table.configure(yscrollcommand=scrollbar_y.set, xscrollcommand=scrollbar_x.set)

        # ---------- Output ----------
        output_frame = ttk.Frame(self.root)
        output_frame.grid(row=10, column=0, columnspan=4, sticky="nsew", padx=5, pady=5)
        for i in range(3):
            output_frame.columnconfigure(i, weight=1)

        ttk.Label(output_frame, text="Log:").grid(row=0, column=0, sticky="w", padx=5, pady=5)
        self.output_display = tk.Text(output_frame, height=30, width=40, state="disabled")
        self.output_display.grid(row=1, column=0, sticky="nsew", padx=5, pady=5)

        ttk.Label(output_frame, text="HUMAN_REVIEW:").grid(row=0, column=1, sticky="w", padx=5, pady=5)
        self.thought_display = tk.Text(output_frame, height=30, width=40, state="disabled")
        self.thought_display.grid(row=1, column=1, sticky="nsew", padx=5, pady=5)

        ttk.Label(output_frame, text="THOUGHT:").grid(row=0, column=2, sticky="w", padx=5, pady=5)
        self.decision_display = tk.Text(output_frame, height=30, width=40, state="disabled")
        self.decision_display.grid(row=1, column=2, sticky="nsew", padx=5, pady=5)

        # ---------- Other ----------
        ttk.Button(self.root, text="Clear Log", command=self.clear_log
                   ).grid(row=15, column=0, columnspan=4, pady=5)

        for col in range(4):
            self.root.columnconfigure(col, weight=1)

    def apply_dark_theme(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")

        style.configure(".", background="#2b2b2b", foreground="#ffffff", fieldbackground="#3c3f41")
        style.configure("Treeview", background="#3c3f41", fieldbackground="#3c3f41", foreground="white")
        style.configure("Treeview.Heading", background="#2b2b2b", foreground="white")
        style.configure("TButton", background="#3c3f41", foreground="white")
        style.configure("TMenubutton", background="#3c3f41", foreground="white")
        style.configure("TEntry", fieldbackground="#3c3f41", foreground="white")

        self.root.configure(bg="#2b2b2b")

        self.text_input.configure(bg="#3c3f41", fg="white", insertbackground="white")
        self.text_input.configure(bg="#3c3f41", fg="white", insertbackground="white")
        for w in (self.output_display, self.thought_display, self.decision_display):
            w.configure(bg="#3c3f41", fg="white", insertbackground="white")

        self.root.option_add('*TMenubutton*Background', '#3c3f41')
        self.root.option_add('*TMenubutton*Foreground', 'white')
        self.root.option_add('*Menu.background', '#3c3f41')
        self.root.option_add('*Menu.foreground', 'white')

    def create_tray_icon(self):
        def on_quit(icon, item):
            icon.stop()
            self.root.quit()

        image = Image.new("RGB", (64, 64), "black")
        draw = ImageDraw.Draw(image)
        draw.rectangle((16, 16, 48, 48), fill="white")
        menu = pystray.Menu(pystray.MenuItem("Quit", on_quit))
        icon = pystray.Icon("PerceptionGUI", image, "Perception GUI", menu)
        icon.run()

    # ------------------------------------------------------------------ #
    #                       Process Logic
    # ------------------------------------------------------------------ #
    def start_new_task(self):
        if self.message_role_var.get() != MsgRole.TASK.value:
            messagebox.showwarning("Role Mismatch", "Set role to 'task' to start a new task.")
            return

        content = self.text_input.get("1.0", "end").strip()
        if not content:
            messagebox.showwarning("Empty Input", "Please enter a task description.")
            return

        task_id = str(uuid.uuid4())
        ts = datetime.datetime.now().isoformat()

        memory = MemoryItem(
            agent_id="GUI",
            msg_role=MsgRole.TASK,
            task_id=task_id,
            type=self.content_type_var.get(),
            content=content,
            source="human",
            meta={"priority": self.priority_var.get()},
            ts=time.time()
        )  # type: ignore

        self.task_records[task_id] = memory
        self.task_table.insert("", "end", iid=task_id, values=(task_id, content, self.priority_var.get(), ts))

        self.log_output(f"[NEW TASK] [{ts}] [{task_id}] {memory.to_summary_line()}")
        logger.info("[PerceptionGUI.start_new_task] New task created: %s", memory.to_summary_line())

        self.text_input.delete("1.0", "end")

        dispatch_memory_item(memory, self.perception.input_queue, getattr(self.perception, 'loop', None))

    def submit_input(self):
        content = self.text_input.get("1.0", "end").strip()
        if not content:
            messagebox.showwarning("Empty Input", "Please enter content.")
            return

        role = self.message_role_var.get()
        content_type = self.content_type_var.get()
        priority = self.priority_var.get()

        task_id: Optional[str] = None
        if role == MsgRole.FEEDBACK.value:
            if not self.task_records:
                messagebox.showerror("No Task", "No task to provide feedback on.")
                return
            task_id = self.select_task()
            if not task_id:
                return
            try:
                fb_meta = json.loads(content)
            except json.JSONDecodeError:
                fb_meta = {"notes": content}

            mem = MemoryItem(
                agent_id="GUI",
                source="human",
                msg_role=MsgRole.FEEDBACK,
                task_id=task_id,
                type="feedback",
                content="external_feedback",
                meta=fb_meta | {"priority": priority},
                ts=time.time()
            )  # type: ignore
            dispatch_memory_item(mem, self.perception.input_queue, getattr(self.perception, 'loop', None))
            self.log_output(f"[{datetime.datetime.now().isoformat()}] [FEEDBACK→{task_id}] sent", target="log")
            self.text_input.delete("1.0", "end")
            return

        if role == MsgRole.PROFILE_ADJUST.value:
            delta_json = simpledialog.askstring("Profile Δ", "Enter profile_delta JSON:")
            try:
                delta = json.loads(delta_json) if delta_json else {}
            except json.JSONDecodeError:
                messagebox.showerror("Format error", "JSON cannot be parsed")
                return

            mem = MemoryItem(
                agent_id="GUI",
                source="user",
                msg_role=MsgRole.PROFILE_ADJUST,
                task_id=None,
                type="profile_feedback",
                content="Profile Adjustment Request",
                meta={"profile_delta": delta, "priority": priority},
            )  # type: ignore

            dispatch_memory_item(mem, self.perception.input_queue, getattr(self.perception, 'loop', None))
            self.log_output(f"[{datetime.datetime.now().isoformat()}] [PROFILE] profile_delta 提交成功")
            logger.info("[PerceptionGUI.submit_input] Profile adjustment submitted.")
            self.text_input.delete("1.0", "end")
            return

        perception_data = {
            "input": content,
            "priority": priority,
            "type": content_type
        }

        result = self.perception(perception_data)
        memory = result["events"][0]
        memory.type = content_type
        memory.task_id = task_id
        memory.source = "user"
        memory.meta["priority"] = priority

        self.log_output(f"[{datetime.datetime.now().isoformat()}] [{task_id or 'N/A'}] {memory.to_summary_line()}")
        logger.info("[PerceptionGUI.submit_input] Input submitted: %s", memory.to_summary_line())

        self.text_input.delete("1.0", "end")

        dispatch_memory_item(memory, self.perception.input_queue, getattr(self.perception, 'loop', None))

    def on_msg_role_change(self, *args):
        role_value = self.message_role_var.get()
        logger.info("[PerceptionGUI.on_msg_role_change] Role changed to: %s", role_value)

        if role_value == "profile_adjust":
            example_json = json.dumps(PROFILE_DELTA_TEMPLATE, indent=2)
            self.text_input.delete("1.0", "end")
            self.text_input.insert("1.0", example_json)
            logger.info("[PerceptionGUI.on_msg_role_change] Inserted example profile adjustment JSON.")

        elif role_value == "feedback":
            example_feedback = {
                "safety_violation": False,
                "batch_success_rate": 1.0,
                "defect_rate": 0.0,
                "cycle_time": 100.0,
                "energy_consumption": 50.0,
                "additional_notes": "Please fill in the supplementary description according to the actual situation."
            }
            feedback_json = json.dumps(example_feedback, indent=2)
            self.text_input.delete("1.0", "end")
            self.text_input.insert("1.0", feedback_json)
            logger.info("[PerceptionGUI.on_msg_role_change] Inserted example feedback JSON.")

    def stop_agent(self):
        if not hasattr(self, "perception") or not getattr(self.perception, "input_queue", None):
            logger.warning("[PerceptionGUI.stop_agent] Input queue not available.")
            return

        try:
            asyncio.run_coroutine_threadsafe(
                self.perception.input_queue.put({"input": "stop", "terminate": True}),
                getattr(self.perception, 'loop', None)
            )
            logger.info("[PerceptionGUI.stop_agent] Stop command sent ✅")
        except (RuntimeError, CancelledError) as error:
            logger.error("[PerceptionGUI.stop_agent] Error sending stop command: %s", error)

    def view_task_detail(self):
        selected_items = self.task_table.selection()
        if not selected_items:
            messagebox.showinfo("No Selection", "Please select a task first.")
            logger.warning("[PerceptionGUI.view_task_detail] No task selected.")
            return

        for selected in selected_items:
            memory = self.task_records.get(selected)
            if memory:
                detail_window = tk.Toplevel(self.root)
                detail_window.title(f"Task Details - {selected}")

                text_area = tk.Text(detail_window, width=80, height=30)
                text_area.pack(side="left", fill="both", expand=True, padx=5, pady=5)

                scroll_y = ttk.Scrollbar(detail_window, orient="vertical", command=text_area.yview)
                scroll_y.pack(side="right", fill="y")
                text_area.configure(yscrollcommand=scroll_y.set)

                text_area.insert("1.0", json.dumps(memory.model_dump(), indent=2))
                text_area.config(state="disabled")

                logger.info("[PerceptionGUI.view_task_detail] Opened detail window for task: %s", selected)

    def delete_selected_tasks(self):
        selected_items = self.task_table.selection()
        if not selected_items:
            messagebox.showinfo("No Selection", "Please select tasks to delete.")
            logger.warning("[PerceptionGUI.delete_selected_tasks] No tasks selected for deletion.")
            return

        confirm = messagebox.askyesno("Confirm Delete", "Are you sure you want to delete selected tasks?")
        if confirm:
            for item in selected_items:
                if item in self.task_records:
                    del self.task_records[item]
                    logger.debug("[PerceptionGUI.delete_selected_tasks] Deleted task record: %s", item)
                self.task_table.delete(item)
                logger.debug("[PerceptionGUI.delete_selected_tasks] Deleted task from table: %s", item)
            self.log_output(f"[INFO] Deleted {len(selected_items)} tasks.")
            logger.info("[PerceptionGUI.delete_selected_tasks] Deleted %d tasks.", len(selected_items))

    def export_selected_tasks(self):
        selected_items = self.task_table.selection()
        if not selected_items:
            messagebox.showinfo("No Selection", "Please select tasks to export.")
            logger.warning("[PerceptionGUI.export_selected_tasks] No tasks selected for export.")
            return

        export_data = []
        for item in selected_items:
            memory = self.task_records.get(item)
            if memory:
                export_data.append(memory.model_dump())
                logger.debug("[PerceptionGUI.export_selected_tasks] Prepared task for export: %s", item)

        file_path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON Files", "*.json")])
        if file_path:
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(export_data, f, indent=2)
            self.log_output(f"[INFO] Exported {len(export_data)} tasks to {file_path}")
            logger.info("[PerceptionGUI.export_selected_tasks] Exported %d tasks to %s", len(export_data), file_path)

    def apply_filter(self):
        keyword = self.search_var.get().strip().lower()
        priority_filter = self.filter_priority_var.get()

        logger.info("[PerceptionGUI.apply_filter] Applying filter with keyword: '%s', priority: '%s'", keyword,
                    priority_filter)

        for item in self.task_table.get_children():
            self.task_table.delete(item)

        matched_count = 0
        for tid, memory in self.task_records.items():
            if keyword and keyword not in tid.lower() and keyword not in memory.content.lower():
                continue
            if priority_filter != "All" and memory.meta.get("priority") != priority_filter:
                continue

            ts = datetime.datetime.fromtimestamp(memory.ts).isoformat()
            self.task_table.insert("", "end", iid=tid, values=(tid, memory.content, memory.meta.get("priority"), ts))
            matched_count += 1

        logger.info("[PerceptionGUI.apply_filter] Filtered and displayed %d tasks.", matched_count)

    def clear_log(self):
        logger.info("[PerceptionGUI.clear_log] Clearing log display.")
        self.output_display.config(state="normal")
        self.output_display.delete("1.0", "end")
        self.output_display.config(state="disabled")
        logger.info("[PerceptionGUI.clear_log] Log display cleared.")

    def log_output(self, message: str, target: str = "log"):
        widget_map = {
            "log": self.output_display,
            "human_review": self.thought_display,
            "thought": self.decision_display,
        }
        widget = widget_map.get(target)
        if widget is None:
            logger.warning("[PerceptionGUI.log_output] Unknown target: %s", target)
            return

        widget.config(state="normal")
        widget.insert("end", f"{message}\n")
        widget.see("end")
        widget.config(state="disabled")
        logger.debug("[PerceptionGUI.log_output] Message logged to '%s'.", target)

    def sort_table(self, col):
        logger.info("[PerceptionGUI.sort_table] Sorting table by column: %s", col)
        items = list(self.task_table.get_children())
        try:
            items.sort(key=lambda iid: self.task_table.set(iid, col))
        except Exception as e:
            logger.error("[PerceptionGUI.sort_table] Sorting failed: %s", e)
            return

        for index, iid in enumerate(items):
            self.task_table.move(iid, '', index)

        logger.info("[PerceptionGUI.sort_table] Table sorted by column: %s", col)

    def select_task(self):
        if not self.task_records:
            messagebox.showerror("No Tasks", "No tasks to select.")
            logger.warning("[PerceptionGUI.select_task] No tasks available to select.")
            return None

        options = [f"{i + 1}. {tid}" for i, tid in enumerate(self.task_records.keys())]
        choice_str = "\n".join(options)

        selected = simpledialog.askinteger("Select Task", f"Choose task index:\n{choice_str}")

        if selected and 0 < selected <= len(self.task_records):
            task_id = list(self.task_records.keys())[selected - 1]
            logger.info("[PerceptionGUI.select_task] Selected task: %s", task_id)
            return task_id

        logger.warning("[PerceptionGUI.select_task] Invalid selection or cancelled.")
        return None

    def show_stats(self):
        priority_counts = {"High": 0, "Medium": 0, "Low": 0}

        for memory in self.task_records.values():
            prio = memory.meta.get("priority", "Medium")
            if prio in priority_counts:
                priority_counts[prio] += 1

        logger.info("[PerceptionGUI.show_stats] Task priority counts: %s", priority_counts)

        fig, ax = plt.subplots(figsize=(5, 4))
        ax.bar(priority_counts.keys(), priority_counts.values(), color=["#e74c3c", "#f1c40f", "#2ecc71"])
        ax.set_title("Task Priority Distribution")
        ax.set_ylabel("Number of Tasks")
        ax.set_xlabel("Priority")

        stats_window = tk.Toplevel(self.root)
        stats_window.title("Task Statistics")

        canvas = FigureCanvasTkAgg(fig, master=stats_window)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

        plt.close(fig)
        logger.info("[PerceptionGUI.show_stats] Statistics window displayed.")

    def mainloop(self):
        logger.info("[PerceptionGUI.mainloop] Entering main Tkinter loop.")
        self.root.mainloop()
        logger.info("[PerceptionGUI.mainloop] Main Tkinter loop exited.")

if __name__ == "__main__":
    from logs.logging_config import setup_logging
    setup_logging()

    logger.info("[PerceptionGUI.__main__] Starting GUI in standalone test mode.")

    class DummyPercept:
        def __call__(self, input_data):
            content = input_data["input"]
            content_type = input_data.get("type", "user_input")
            memory = MemoryItem(
                agent_id="dummy",
                source="human",
                msg_role=MsgRole.TASK,
                task_id=str(uuid.uuid4()),
                type=content_type,
                content=content,
                meta={},
                ts=time.time()
            )  # type: ignore
            logger.info("[DummyPercept] Created dummy MemoryItem with content: %s", content)
            return {"events": [memory]}

    root_win = tk.Tk()
    gui_app = PerceptionGUI(DummyPercept(), root_win)
    logger.info("[PerceptionGUI.__main__] GUI instance created, entering main loop.")
    gui_app.mainloop()
    logger.info("[PerceptionGUI.__main__] GUI main loop exited.")