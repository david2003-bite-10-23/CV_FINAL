"""Render training events without mixing terminal control codes into run logs."""
from datetime import datetime, timedelta
import json
import shutil
import sys
import time

PREFIX = "@VISA_TRAIN "


def timestamp():
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")


def emit(kind, **fields):
    print(PREFIX + json.dumps(dict(kind=kind, timestamp=timestamp(), **fields), ensure_ascii=False), flush=True)


class TrainingConsole:
    def __init__(self, stream=None):
        self.stream = sys.stdout if stream is None else stream
        self.interactive = self.stream.isatty()
        self.width = 0
        self.last_update = None
        self.error = None

    def message(self, message, stamp=None):
        self.finish()
        print(f"[{stamp or timestamp()}] {message}", file=self.stream, flush=True)

    def finish(self):
        if self.width:
            print(file=self.stream, flush=True)
            self.width = 0

    def handle(self, line):
        """Return whether a line belongs in the durable diagnostic log."""
        if not line.startswith(PREFIX):
            if line.startswith("BLOCKED:"):
                self.error = line.strip()
            return True
        try:
            event = json.loads(line[len(PREFIX):])
        except json.JSONDecodeError:
            return True
        if event["kind"] == "message":
            self.message(event["message"], event["timestamp"])
            return True
        if event["kind"] != "progress":
            return True
        now = time.monotonic()
        done, total = event["step"], event["steps"]
        if (not self.interactive and done not in (0, total) and self.last_update is not None
                and now - self.last_update < 30):
            return False
        self.last_update = now
        eta = str(timedelta(seconds=round(event["elapsed"]*(total-done)/done))) if done else "--:--:--"
        loss = "--" if event["loss"] is None else f"{event['loss']:.4f}"
        detail = f"{done}/{total} | loss {loss} | ETA {eta}"
        epoch = f"{event['model']} E{event['epoch']:03d}/{event['epochs']:03d}"
        columns = shutil.get_terminal_size((100, 24)).columns if self.interactive else 100
        stamp = event["timestamp"]
        if len(stamp)+len(epoch)+len(detail)+15 >= columns:
            stamp = stamp.split()[1]
        width = max(4, min(16, columns-len(stamp)-len(epoch)-len(detail)-8))
        blocks = int(width*done/total)
        bar = "="*blocks + "-"*(width-blocks)
        output = f"[{stamp}] {epoch} [{bar}] {detail}"
        if self.interactive:
            self.stream.write("\r" + output.ljust(self.width))
            self.stream.flush()
            self.width = len(output)
        else:
            print(output, file=self.stream, flush=True)
        return False
