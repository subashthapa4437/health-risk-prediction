"""
Project GUI Runner

Project:
Predicting Health Risk from Digital Lifestyle Behavior using Machine Learning
and Behavioral Analytics

Purpose:
This Tkinter GUI lets the user run project pipeline files using buttons
instead of typing commands one by one in the terminal.

Why this approach:
- Keeps existing project files unchanged.
- Runs each module using subprocess.
- Shows terminal output inside the GUI.
- Prevents the GUI from freezing by using threading.
- Allows full pipeline execution with one button.

Run:
    python -m src.app_runner
"""

from __future__ import annotations

import os
import sys
import subprocess
import threading
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ============================================================
# COMMAND DEFINITIONS
# ============================================================

COMMANDS = {
    "Build Dataset": [sys.executable, "-m", "src.main"],

    "Test Database Connection": [
    sys.executable,
    "-m",
    "src.database.mysql_connection",
    ],

    "Load Dataset into MySQL": [
        sys.executable,
        "-m",
        "src.database.mysql_loader",
    ],

    "Run EDA": [
        sys.executable,
        "-m",
        "src.analysis.eda",
    ],

    "Run Statistical Analysis": [
        sys.executable,
        "-m",
        "src.analysis.statistical_analysis",
    ],

    "Run Health Risk Model": [
        sys.executable,
        "-m",
        "src.models.health_risk_model",
    ],

    "Run Health Risk Model Tuning": [
        sys.executable,
        "-m",
        "src.models.health_risk_tuning",
    ],

    "Run Multi-Output Model": [
        sys.executable,
        "-m",
        "src.models.multi_output_model",
    ],

    "Run Model Diagnostics": [
        sys.executable,
        "-m",
        "src.models.model_diagnostics",
    ],

    "Run Time-Series Analysis": [
        sys.executable,
        "-m",
        "src.analysis.time_series_analysis",
    ],

    "Run Lifestyle Clustering": [
        sys.executable,
        "-m",
        "src.models.clustering",
    ],

    "Run Anomaly Detection": [
        sys.executable,
        "-m",
        "src.models.anomaly_detection",
    ],

    "Load Outputs into MySQL": [
        sys.executable,
        "-m",
        "src.database.model_output_loader",
    ],

    "Run Tests": [
        sys.executable,
        "-m",
        "pytest",
        "tests/",
        "-v",
    ],
}


FULL_PIPELINE = [
    "Build Dataset",
    "Test Database Connection",
    "Load Dataset into MySQL",
    "Run EDA",
    "Run Statistical Analysis",
    "Run Health Risk Model",
    "Run Health Risk Model Tuning",
    "Run Multi-Output Model",
    "Run Model Diagnostics",
    "Run Time-Series Analysis",
    "Run Lifestyle Clustering",
    "Run Anomaly Detection",
    "Load Outputs into MySQL",
]


# ============================================================
# GUI APPLICATION
# ============================================================

class ProjectRunnerApp:
    """
    Tkinter GUI application for running project modules.
    """

    def __init__(self, root: tk.Tk) -> None:
        """
        Initialize the GUI.
        """

        self.root = root
        self.root.title("Health Risk Prediction Project Runner")
        self.root.geometry("1100x720")
        self.root.minsize(950, 620)

        self.is_running = False
        self.current_process: subprocess.Popen | None = None

        self.setup_style()
        self.create_widgets()

    # --------------------------------------------------------
    # UI SETUP
    # --------------------------------------------------------

    def setup_style(self) -> None:
        """
        Configure basic styling.
        """

        style = ttk.Style()

        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure(
            "Title.TLabel",
            font=("Segoe UI", 18, "bold"),
        )

        style.configure(
            "Section.TLabel",
            font=("Segoe UI", 11, "bold"),
        )

        style.configure(
            "Run.TButton",
            font=("Segoe UI", 10),
            padding=6,
        )

        style.configure(
            "Danger.TButton",
            font=("Segoe UI", 10, "bold"),
            padding=6,
        )

    def create_widgets(self) -> None:
        """
        Create all GUI widgets.
        """

        main_frame = ttk.Frame(self.root, padding=12)
        main_frame.pack(fill=tk.BOTH, expand=True)

        title_label = ttk.Label(
            main_frame,
            text="Health Risk Prediction Project Runner",
            style="Title.TLabel",
        )
        title_label.pack(anchor="w", pady=(0, 8))

        project_path_label = ttk.Label(
            main_frame,
            text=f"Project root: {PROJECT_ROOT}",
        )
        project_path_label.pack(anchor="w", pady=(0, 10))

        content_frame = ttk.Frame(main_frame)
        content_frame.pack(fill=tk.BOTH, expand=True)

        # Left panel for buttons
        button_frame = ttk.LabelFrame(
            content_frame,
            text="Pipeline Controls",
            padding=10,
        )
        button_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))

        # Right panel for logs
        log_frame = ttk.LabelFrame(
            content_frame,
            text="Output Log",
            padding=10,
        )
        log_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.create_buttons(button_frame)
        self.create_log_area(log_frame)

        status_frame = ttk.Frame(main_frame)
        status_frame.pack(fill=tk.X, pady=(10, 0))

        self.status_var = tk.StringVar(value="Ready")
        self.status_label = ttk.Label(
            status_frame,
            textvariable=self.status_var,
            font=("Segoe UI", 10, "bold"),
        )
        self.status_label.pack(side=tk.LEFT)

    def create_buttons(self, parent: ttk.Frame) -> None:
        """
        Create pipeline buttons.
        """

        self.buttons: list[ttk.Button] = []

        full_pipeline_button = ttk.Button(
            parent,
            text="Run Full Pipeline",
            style="Danger.TButton",
            command=self.run_full_pipeline,
        )
        full_pipeline_button.pack(fill=tk.X, pady=(0, 10))
        self.buttons.append(full_pipeline_button)

        ttk.Separator(parent).pack(fill=tk.X, pady=8)

        section_label = ttk.Label(
            parent,
            text="Run Individual Steps",
            style="Section.TLabel",
        )
        section_label.pack(anchor="w", pady=(0, 8))

        for command_name in COMMANDS:
            button = ttk.Button(
                parent,
                text=command_name,
                style="Run.TButton",
                command=lambda name=command_name: self.run_single_command(name),
            )
            button.pack(fill=tk.X, pady=3)
            self.buttons.append(button)

        ttk.Separator(parent).pack(fill=tk.X, pady=8)
        

    def create_log_area(self, parent: ttk.Frame) -> None:
        """
        Create log output area with Clear Log and Stop buttons always visible.

        These buttons are placed above the log box, so they remain visible even
        when many pipeline buttons exist on the left side.
        """

        # --------------------------------------------------------
        # Top control buttons for log area
        # --------------------------------------------------------

        log_control_frame = ttk.Frame(parent)
        log_control_frame.pack(fill=tk.X, pady=(0, 8))

        clear_button = ttk.Button(
            log_control_frame,
            text="Clear Log",
            command=self.clear_log,
        )
        clear_button.pack(side=tk.LEFT, padx=(0, 8))

        stop_button = ttk.Button(
            log_control_frame,
            text="Stop Running Process",
            command=self.stop_process,
        )
        stop_button.pack(side=tk.LEFT)

        # --------------------------------------------------------
        # Log text area
        # --------------------------------------------------------

        log_text_frame = ttk.Frame(parent)
        log_text_frame.pack(fill=tk.BOTH, expand=True)

        self.log_text = tk.Text(
            log_text_frame,
            wrap=tk.WORD,
            font=("Consolas", 10),
            bg="#111111",
            fg="#eeeeee",
            insertbackground="#ffffff",
        )

        scrollbar = ttk.Scrollbar(
            log_text_frame,
            orient=tk.VERTICAL,
            command=self.log_text.yview,
        )

        self.log_text.configure(yscrollcommand=scrollbar.set)

        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

    # --------------------------------------------------------
    # LOGGING
    # --------------------------------------------------------

    def append_log(self, message: str) -> None:
        """
        Safely append text to log area from any thread.
        """

        def write_message() -> None:
            self.log_text.insert(tk.END, message)
            self.log_text.see(tk.END)

        self.root.after(0, write_message)

    def clear_log(self) -> None:
        """
        Clear log text area.
        """

        self.log_text.delete("1.0", tk.END)

    def set_status(self, message: str) -> None:
        """
        Safely update status label.
        """

        self.root.after(0, lambda: self.status_var.set(message))

    # --------------------------------------------------------
    # BUTTON STATE
    # --------------------------------------------------------

    def set_buttons_enabled(self, enabled: bool) -> None:
        """
        Enable or disable run buttons safely.

        Clear Log and Stop buttons are not disabled because they are not stored
        inside self.buttons.
        """

        def update_buttons() -> None:
            for button in self.buttons:
                if enabled:
                    button.state(["!disabled"])
                else:
                    button.state(["disabled"])

        self.root.after(0, update_buttons)

    # --------------------------------------------------------
    # COMMAND EXECUTION
    # --------------------------------------------------------

    def run_single_command(self, command_name: str) -> None:
        """
        Run one selected command in a background thread.
        """

        if self.is_running:
            messagebox.showwarning(
                "Process Running",
                "A process is already running. Please wait or stop it first.",
            )
            return

        thread = threading.Thread(
            target=self._run_single_command_thread,
            args=(command_name,),
            daemon=True,
        )
        thread.start()

    def _run_single_command_thread(self, command_name: str) -> None:
        """
        Background thread for running one command.
        """

        self.is_running = True
        self.set_buttons_enabled(False)

        try:
            self.run_command(command_name)

        finally:
            self.is_running = False
            self.current_process = None
            self.set_buttons_enabled(True)
            self.set_status("Ready")

    def run_full_pipeline(self) -> None:
        """
        Run the full project pipeline in order.
        """

        if self.is_running:
            messagebox.showwarning(
                "Process Running",
                "A process is already running. Please wait or stop it first.",
            )
            return

        confirm = messagebox.askyesno(
            "Run Full Pipeline",
            "This will run all major project steps in order. Continue?",
        )

        if not confirm:
            return

        thread = threading.Thread(
            target=self._run_full_pipeline_thread,
            daemon=True,
        )
        thread.start()

    def _run_full_pipeline_thread(self) -> None:
        """
        Background thread for full pipeline execution.
        """

        self.is_running = True
        self.set_buttons_enabled(False)

        try:
            self.append_log("\n" + "=" * 90 + "\n")
            self.append_log("STARTING FULL PIPELINE\n")
            self.append_log("=" * 90 + "\n")

            for command_name in FULL_PIPELINE:
                return_code = self.run_command(command_name)

                if return_code != 0:
                    self.append_log("\n" + "!" * 90 + "\n")
                    self.append_log(
                        f"FULL PIPELINE STOPPED because '{command_name}' failed.\n"
                    )
                    self.append_log("!" * 90 + "\n")
                    return

            self.append_log("\n" + "=" * 90 + "\n")
            self.append_log("FULL PIPELINE COMPLETED SUCCESSFULLY\n")
            self.append_log("=" * 90 + "\n")

        finally:
            self.is_running = False
            self.current_process = None
            self.set_buttons_enabled(True)
            self.set_status("Ready")

    def run_command(self, command_name: str) -> int:
        """
        Run one command and stream output into GUI.

        Returns
        -------
        int
            Process return code.
        """

        command = COMMANDS[command_name]

        self.set_status(f"Running: {command_name}")

        self.append_log("\n" + "=" * 90 + "\n")
        self.append_log(f"RUNNING: {command_name}\n")
        self.append_log(f"COMMAND: {' '.join(command)}\n")
        self.append_log("=" * 90 + "\n")

        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"

        try:
            self.current_process = subprocess.Popen(
                command,
                cwd=PROJECT_ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )

            assert self.current_process.stdout is not None

            for line in self.current_process.stdout:
                self.append_log(line)

            self.current_process.wait()

            return_code = self.current_process.returncode

            if return_code == 0:
                self.append_log(f"\nSUCCESS: {command_name} completed.\n")
            else:
                self.append_log(
                    f"\nFAILED: {command_name} exited with code {return_code}.\n"
                )

            return return_code

        except FileNotFoundError as error:
            self.append_log(f"\nERROR: Command not found: {error}\n")
            return 1

        except Exception as error:
            self.append_log(f"\nERROR while running {command_name}: {error}\n")
            return 1

    def stop_process(self) -> None:
        """
        Stop currently running subprocess.
        """

        if self.current_process is None:
            messagebox.showinfo(
                "No Process",
                "No process is currently running.",
            )
            return

        confirm = messagebox.askyesno(
            "Stop Process",
            "Are you sure you want to stop the running process?",
        )

        if not confirm:
            return

        try:
            self.current_process.terminate()
            self.append_log("\nProcess termination requested.\n")
            self.set_status("Stopping process...")

        except Exception as error:
            self.append_log(f"\nError stopping process: {error}\n")


# ============================================================
# MAIN ENTRY POINT
# ============================================================

def main() -> None:
    """
    Start Tkinter GUI.
    """

    root = tk.Tk()
    app = ProjectRunnerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()