from datasets import load_dataset
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader
import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from torch.optim import AdamW
tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
model = DistilBertForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=2)

#dataset that we use from hugging face
ds = load_dataset("deepset/prompt-injections")
#labels as in our features and how our model learns
x = ds["train"]["text"]
y = ds["train"]["label"]
#Tokenize
x_encode = tokenizer(list(x),padding=True,truncation = True,return_tensors = "pt",max_length=512)

#pytorch dataset
class PromptInjectionDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels



    def __len__(self):
        return len(self.labels)



    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

updated_data = PromptInjectionDataset(x_encode, y)
#updating our pytorch dataset
train_loader = DataLoader(updated_data, batch_size= 16, shuffle=True)
#optimizer
optimizer = AdamW(model.parameters(), lr=2e-5)

#training loop
epochs = 3
print("Abt to start training")

for epoch in range(epochs):
    model.train()
    total_loss = 0
    for batch in train_loader:
        input_ids = batch['input_ids']
        attention_mask = batch['attention_mask']
        labels = batch['labels']

        optimizer.zero_grad()
        outputs = model(input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels)
        loss = outputs.loss

        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch + 1} complete | Loss: {total_loss:.4f}")

#tokenize test data
x_test = ds["test"]["text"]
y_test = ds["test"]["label"]
x_test_encode = tokenizer(list(x_test), padding=True, truncation=True, return_tensors="pt", max_length=512)

test_data = PromptInjectionDataset(x_test_encode, y_test)
test_dataloader = DataLoader(test_data, batch_size=16, shuffle=False)

all_preds = []
all_labels = []
#Evaluate
model.eval()
with torch.no_grad():
    for batch in test_dataloader:
        input_ids = batch['input_ids']
        attention_mask = batch['attention_mask']
        labels = batch['labels']
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        predictions = torch.argmax(outputs.logits, dim=1)
        all_preds.extend(predictions.numpy())
        all_labels.extend(labels.numpy())

print(classification_report(all_labels, all_preds))

