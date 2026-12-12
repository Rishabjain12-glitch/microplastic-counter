import sys
import review


def main():
    shard_idx, shard_total = (int(x) for x in sys.argv[1].split("/"))
    with open(review.LIST_FILE, encoding="utf-8") as fh:
        entries = [line.strip() for line in fh if line.strip()]
    for idx, img_path in enumerate(entries):
        if idx % shard_total == shard_idx:
            review.one(img_path)


if __name__ == "__main__":
    main()
