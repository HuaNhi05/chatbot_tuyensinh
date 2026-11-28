from datasets import load_dataset

print("Dang tai du lieu QA...")

qa = load_dataset("ura-hcmut/VixSTORY", "qa")

print("Dang tai du lieu Corpus...")

corpus = load_dataset(
    "ura-hcmut/VixSTORY",
    "corpus",
    split="corpus"
)

print("Dang luu du lieu...")

qa.save_to_disk("qa")
corpus.save_to_disk("corpus")

print("Da tai va luu VixSTORY thanh cong!")
print("So luong tai lieu Corpus:", len(corpus))
