import jsonlines
import pandas as pd

def jsonl_to_csv(jsonl_path, csv_path):
    data = []
    with jsonlines.open(jsonl_path, mode='r') as reader:
        for obj in reader:
            data.append(obj)

    df = pd.DataFrame(data)

    df.to_csv(csv_path, index=False)
    print(f"Converted {jsonl_path} to {csv_path}")

# Example usage
if __name__ == "__main__":
    input_jsonl = "../test/speaker_recognition_0/youtube_last/version1_speaker.jsonl"
    output_csv = "../test/speaker_recognition_0/youtube_last/version1_speaker.csv"
    jsonl_to_csv(input_jsonl, output_csv)
