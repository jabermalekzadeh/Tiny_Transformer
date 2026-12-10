from pathlib import Path


class LoadText():
    def __init__(self, file_name, test_size):
        self.file_name = file_name
        self.test_size = test_size

    def load_data(self):
        path = Path("../data") / self.file_name
        with path.open(encoding="utf-8") as f:
            lines = f.readlines()

        # Optionally clean and strip lines
        lines = [line.strip() for line in lines if len(line.strip()) > 0]

        # Create a dummy HuggingFace-style dictionary to be compatible with your DataToPairs class
        data = {
            "train": [{"text": line} for line in lines[:-self.test_size]],
            "test": [{"text": line} for line in lines[-self.test_size:]],  # optional test split
        }
        return data
