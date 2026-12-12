"""Foreground status with a per-unit ETA and a heartbeat during long fits."""
from datetime import datetime
import shutil
import sys
from threading import Event, Lock, Thread
import time
from unicodedata import east_asian_width


def duration(seconds):
    hours, rest = divmod(max(0, int(seconds)), 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}"


def columns(text):
    return sum(2 if east_asian_width(char) in ("F", "W") else 1 for char in text)


class Progress:
    def __init__(self):
        self.tty = sys.stdout.isatty()
        self.lock, self.closed = Lock(), Event()
        self.state = None
        self.width = 0
        self.last = 0.

    def __enter__(self):
        self.thread = Thread(target=self.heartbeat, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.closed.set()
        self.thread.join()
        with self.lock:
            self.clear()

    def heartbeat(self):
        while not self.closed.wait(5):
            with self.lock:
                self.render()

    def clear(self):
        if self.tty and self.width:
            print("\r" + " "*self.width + "\r", end="", flush=True)
            self.width = 0

    def message(self, text):
        with self.lock:
            self.clear()
            print(f"[{datetime.now().astimezone():%Y-%m-%d %H:%M:%S %z}] {text}",flush=True)

    def begin(self, stage, index, total, unit):
        with self.lock:
            self.state = dict(stage=stage,index=index,total=total,unit=unit,done=0.,started=time.monotonic(),
                              detail="",baseline=None,sampled_at=None,eta=None)
            self.render(force=True)

    def advance(self, fraction=None, detail="", cached=False):
        with self.lock:
            if self.state is None:
                return
            state = self.state
            if detail:
                state["detail"] = detail
            fraction = state["done"] if fraction is None else min(1.,max(state["done"],fraction))
            now = time.monotonic()
            if cached or state["baseline"] is None:
                state.update(baseline=fraction,sampled_at=now)
                if cached:
                    state["eta"] = None
            elif fraction > state["done"] and fraction > state["baseline"]:
                elapsed = now-state["sampled_at"]
                state["eta"] = now + (elapsed*(1-fraction))/(fraction-state["baseline"])
            state["done"] = fraction
            self.render()

    def finish(self, status):
        with self.lock:
            self.clear()
            if self.state is not None:
                state = self.state
                elapsed = duration(time.monotonic()-state["started"])
                print(f"[{datetime.now().astimezone():%Y-%m-%d %H:%M:%S %z}] "
                      f"{state['stage']} {state['index']}/{state['total']} {state['unit']} | {status} | {elapsed}",flush=True)
            self.state = None

    def render(self, force=False):
        if self.state is None:
            return
        now = time.monotonic()
        if not force and now-self.last < (1 if self.tty else 12):
            return
        self.last = now
        p = self.state
        fill = int(12*p["done"])
        eta = duration(p["eta"]-now) if p["eta"] is not None and p["eta"]>now else "--:--:--"
        label = f"{p['stage']} {p['index']:02}/{p['total']:02} {p['unit']}"
        line = f"{label} [{'#'*fill}{'-'*(12-fill)}] {p['done']:5.1%} ETA {eta}"
        if p["detail"]:
            line += " | " + p["detail"]
        if self.tty:
            maximum = shutil.get_terminal_size(fallback=(120,25)).columns-1
            while columns(line)>maximum and len(line)>1:
                line=line[:-1]
            width = columns(line)
            print("\r"+line+" "*max(0,self.width-width),end="",flush=True)
            self.width=width
        else:
            print(f"[{datetime.now().astimezone():%H:%M:%S}] {line}",flush=True)
