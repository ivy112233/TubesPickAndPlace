"""Rack geometry, occupancy display and pointer selection for both GUIs."""
import tkinter as tk

ROWS = tuple("ABCDEFGHJK")


def rack_geometry(width: float, height: float) -> tuple[float, float, float, float]:
    """Use the full rack panel, with the same cell geometry for drawing and clicks."""
    return 32., 25., max(1., (width - 42) / 10.), max(1., (height - 34) / 10.)


def slot_at(x: float, y: float, width: float, height: float) -> str | None:
    x0, y0, cell_width, cell_height = rack_geometry(width, height)
    if not (x0 <= x < x0 + 10 * cell_width and y0 <= y < y0 + 10 * cell_height):
        return None
    column, row = int((x - x0) // cell_width), int((y - y0) // cell_height)
    return f"{ROWS[row]}{column + 1}" if 0 <= row < 10 and 0 <= column < 10 else None


class RackCanvas(tk.Canvas):
    """Selectable A1..K10 canvas; unknown occupancy is never presented as empty."""

    def __init__(self, parent, selected, callback, *, hover_text=None):
        super().__init__(parent, background="white", highlightthickness=0, width=320, height=280)
        self.selected, self.callback = selected, callback
        self.hover_text = hover_text
        self.occupancy = {}
        self.enabled = True
        self.hovered = None
        self.bind("<Motion>", self.hover)
        self.bind("<Leave>", lambda event: self.hover(None))
        self.bind("<Configure>", lambda event: self.redraw())
        self.bind("<Button-1>", self.clicked)

    def hover(self, event):
        slot = slot_at(event.x, event.y, self.winfo_width(), self.winfo_height()) if event else None
        if slot != self.hovered:
            self.hovered = slot
            self.delete("tooltip")
            if self.hover_text is not None:
                self.hover_text.set("")
            if slot:
                state = self.occupancy.get(slot)
                text = "有管" if state is True else "空槽" if state is False else "待确认"
                if self.hover_text is not None:
                    self.hover_text.set(f"{slot} · {text}")
                else:
                    self.create_text(self.winfo_width() - 8, 10, anchor="ne",
                                     text=f"{slot} · {text}", fill="#2563eb", tags="tooltip")

    def clicked(self, event) -> None:
        if self.enabled:
            slot = slot_at(event.x, event.y, self.winfo_width(), self.winfo_height())
            if slot:
                self.callback(slot)

    def redraw(self) -> None:
        self.delete("all")
        self.hover(None)
        x0, y0, cell_width, cell_height = rack_geometry(self.winfo_width(), self.winfo_height())
        cell = min(cell_width, cell_height)
        font = ("Sans", max(7, int(cell * .25)))
        for column in range(10):
            self.create_text(x0 + (column + .5) * cell_width, y0 - 12, text=str(column + 1), font=font)
        for row, letter in enumerate(ROWS):
            self.create_text(x0 - 16, y0 + (row + .5) * cell_height, text=letter, font=font)
            for column in range(10):
                slot = f"{letter}{column + 1}"
                left, top = x0 + column * cell_width, y0 + row * cell_height
                selected = slot == self.selected
                self.create_rectangle(left + 1.5, top + 1.5, left + cell_width - 1.5, top + cell_height - 1.5,
                                      fill="#dbeafe" if selected else "#f1f5f9",
                                      outline="#2563eb" if selected else "#e2e8f0",
                                      width=2 if selected else 1)
                value = self.occupancy.get(slot)
                color = "#e85468" if value is True else "white" if value is False else "#e2e8f0"
                cx, cy, radius = left + cell_width / 2, top + cell_height / 2, cell * .27
                self.create_oval(cx - radius, cy - radius, cx + radius, cy + radius,
                                 fill=color, outline="#94a3b8", width=1, tags=(slot,))
