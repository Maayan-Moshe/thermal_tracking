"""Local, keyboard-accessible manual review of prerecorded video."""

from __future__ import annotations

import tkinter as tk
from collections.abc import Callable
from tkinter import messagebox, ttk

from av import FFmpegError

from ..data_io.editor import ReviewEditor
from ..review import Box, VISIBLE, VISIBILITIES, get_label
from .canvas import BoxCanvas


class Controls(ttk.Frame):
    """Provide the draft fields and navigation controls for one frame."""

    def __init__(self, root: tk.Tk, reviewer: Reviewer) -> None:
        """Build a fixed sidebar next to the resizable image."""
        super().__init__(root, padding=14)
        self.heading = tk.StringVar(self)
        self.progress = tk.StringVar(self)
        self.coordinates = tk.StringVar(self)
        self.jump = tk.StringVar(self)
        self.shot = tk.StringVar(self)
        self.state = tk.StringVar(self)
        self.reason = tk.StringVar(self)
        self.end = tk.StringVar(self)
        ttk.Label(self, textvariable=self.heading,
                  font="TkHeadingFont").pack(anchor="w")
        ttk.Label(self, textvariable=self.progress).pack(anchor="w")
        nav = ttk.Frame(self)
        nav.pack(fill="x", pady=6)
        ttk.Button(nav, text="Previous", command=lambda: reviewer.step(-1)
                   ).pack(side="left")
        ttk.Button(nav, text="Next", command=lambda: reviewer.step(1)
                   ).pack(side="right")
        jump = ttk.Frame(self)
        jump.pack(fill="x")
        field = ttk.Entry(jump, textvariable=self.jump, width=8)
        field.pack(side="left")
        field.bind("<Return>", lambda _: reviewer.go())
        ttk.Button(jump, text="Go to frame", command=reviewer.go
                   ).pack(side="right")
        self.button("Next unreviewed", reviewer.resume)
        ttk.Separator(self).pack(fill="x", pady=8)
        self.entry("Shot (increase by 1 at a cut)", self.shot)
        ttk.Label(self, text="Visibility").pack(anchor="w", pady=(6, 0))
        selection = ttk.Combobox(
            self, textvariable=self.state, state="readonly",
            values=["unreviewed", *sorted(VISIBILITIES)],
        )
        selection.pack(fill="x")
        selection.bind("<<ComboboxSelected>>",
                       lambda _: reviewer.change_state())
        ttk.Label(self, text="Drag on the image to draw a box.").pack(
            anchor="w", pady=(10, 0)
        )
        ttk.Label(self, textvariable=self.coordinates).pack(anchor="w")
        self.button("Clear box", reviewer.clear_box)
        self.entry("Reason if visible without a box", self.reason)
        self.entry("Apply through frame (inclusive)", self.end)
        self.button("Save & next  (Ctrl+S)", reviewer.save)
        self.button("Save & previous", lambda: reviewer.save(previous=True))
        self.button("Discard draft", reviewer.reload)
        ttk.Separator(self).pack(fill="x", pady=8)
        self.button("Finish & export PNGs", reviewer.export)

    def entry(self, title: str, variable: tk.StringVar) -> None:
        """Add a labeled edit field to the sidebar."""
        ttk.Label(self, text=title).pack(anchor="w", pady=(6, 0))
        ttk.Entry(self, textvariable=variable).pack(fill="x")

    def button(self, title: str, command: Callable[[], None]) -> None:
        """Add a full-width action button."""
        ttk.Button(self, text=title, command=command).pack(fill="x", pady=3)


class Reviewer:
    """Keep the current frame and draft separate from saved CSV labels."""

    def __init__(self, root: tk.Tk, editor: ReviewEditor) -> None:
        """Open at the first unreviewed frame, or frame zero if complete."""
        self.root, self.editor = root, editor
        self.export_requested = False
        self.index = -1
        root.title(f"Manual review - {editor.paths.movie.name}")
        width = min(960, root.winfo_screenwidth() - 40)
        root.geometry(f"{width}x{min(900, root.winfo_screenheight() - 90)}")
        self.controls = Controls(root, self)
        self.controls.pack(side="right", fill="y")
        self.canvas = BoxCanvas(root, self.on_draw)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Left>", lambda _: self.step(-1))
        self.canvas.bind("<Right>", lambda _: self.step(1))
        root.bind("<Control-s>", lambda _: self.save())
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.update_idletasks()
        root.minsize(520, self.controls.winfo_reqheight())
        self.show(self.get_pending() or 0)

    def get_pending(self) -> int | None:
        """Find the next unreviewed frame, wrapping around once."""
        labels = self.editor.labels
        for offset in range(1, len(labels) + 1):
            index = (self.index + offset) % len(labels)
            if labels[index].shot is None:
                return index
        return None

    def resume(self) -> None:
        """Navigate to the next pending review if one exists."""
        pending = self.get_pending()
        if pending is None:
            messagebox.showinfo("Review", "All frames reviewed.")
        else:
            self.navigate(pending)

    def show(self, index: int) -> None:
        """Load the source image before changing the current frame."""
        image = self.editor.reader.get_image(index)
        if image.size != self.editor.size:
            raise ValueError(f"Frame {index}: image dimensions changed")
        self.index = index
        self.canvas.show(image, self.editor.labels[index].box)
        self.reload()

    def reload(self) -> None:
        """Restore the current frame's last saved draft and progress."""
        panel, labels = self.controls, self.editor.labels
        label = labels[self.index]
        done = sum(item.shot is not None for item in labels)
        panel.heading.set(f"Frame {self.index}  |  Slice {self.index + 1}")
        panel.progress.set(f"{done} / {len(labels)} reviewed")
        panel.jump.set(str(self.index))
        panel.end.set(str(self.index))
        panel.shot.set(str(self.editor.get_shot(self.index)))
        panel.state.set(label.visibility)
        panel.reason.set(label.reason)
        self.canvas.box = label.box
        self.canvas.draw_box()
        self.update_coordinates()
        self.saved = self.get_draft()
        self.canvas.focus_set()

    def update_coordinates(self) -> None:
        """Display source coordinates rather than scaled canvas pixels."""
        box = self.canvas.box
        self.controls.coordinates.set(f"xywh: {box}" if box else "No box")

    def change_state(self) -> None:
        """Remove incompatible data when switching to a nonvisible state."""
        if self.controls.state.get() not in VISIBLE:
            self.clear_box()
            self.controls.reason.set("")

    def clear_box(self) -> None:
        """Clear the draft overlay, not the saved CSV."""
        self.canvas.box = None
        self.canvas.draw_box()
        self.update_coordinates()

    def on_draw(self) -> None:
        """Default new rectangles to visible, retaining partial visibility."""
        if self.controls.state.get() not in VISIBLE:
            self.controls.state.set("visible")
        self.controls.reason.set("")
        self.update_coordinates()

    def get_draft(self) -> tuple[str, str, Box | None, str, str]:
        """Capture the editable fields to detect unsaved work."""
        panel = self.controls
        return (panel.shot.get(), panel.state.get(), self.canvas.box,
                panel.reason.get().strip(), panel.end.get())

    def can_leave(self) -> bool:
        """Ask before dropping edits through navigation or closing."""
        return self.get_draft() == self.saved or messagebox.askyesno(
            "Unsaved draft", "Discard the current unsaved changes?"
        )

    def step(self, delta: int) -> None:
        """Step within the decoded frame range."""
        self.navigate(min(len(self.editor.labels) - 1,
                          max(0, self.index + delta)))

    def go(self) -> None:
        """Jump to the zero-based frame entered by the reviewer."""
        try:
            self.navigate(int(self.controls.jump.get()))
        except ValueError:
            messagebox.showerror("Frame", "Enter a whole frame number.")

    def navigate(self, index: int) -> None:
        """Validate a requested jump and keep the draft on read failure."""
        if not 0 <= index < len(self.editor.labels):
            messagebox.showerror("Frame", "Frame outside the movie.")
        elif self.index != index and self.can_leave():
            try:
                self.show(index)
            except (OSError, ValueError, FFmpegError) as error:
                messagebox.showerror("Cannot read frame", str(error))

    def save(self, *, previous: bool = False) -> None:
        """Save the draft, then move before or after the saved range."""
        shot, state, box, reason, through = self.get_draft()
        try:
            end = int(through)
            label = get_label("" if state == "unreviewed" else shot,
                              state, box, reason)
            is_range = self.index < end < len(self.editor.labels)
            if is_range and box is None and not messagebox.askyesno(
                "Replace range", "Replace all labels and boxes on frames "
                f"{self.index} through {end} with '{state}'?"
            ):
                return
            self.editor.apply(self.index, end, label)
        except (ValueError, OSError) as error:
            messagebox.showerror("Cannot save labels", str(error))
            return
        self.reload()
        self.step(-1 if previous else end + 1 - self.index)

    def close(self) -> None:
        """Exit without regenerating the saved-label export."""
        if self.can_leave():
            self.root.destroy()

    def export(self) -> None:
        """Request a full export of saved edits after closing the reader."""
        if self.can_leave() and messagebox.askyesno(
            "Export saved labels",
            "Close and replace the review PNGs and report from the CSV?"
        ):
            self.export_requested = True
            self.root.destroy()


def run_reviewer(editor: ReviewEditor) -> bool:
    """Run Tk and return whether the user confirmed a fresh export."""
    root = tk.Tk()
    reviewer = Reviewer(root, editor)
    root.mainloop()
    return reviewer.export_requested
