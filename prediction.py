
import os
import json
import dspy
import anthropic
from dotenv import load_dotenv
from datatypes import gen_Dataset, PredictionResult


load_dotenv()
api_key = os.getenv("ANTHROPIC_API_KEY")

#LLM model
client = anthropic.Anthropic(api_key=api_key)
def tag_with_model(sentence, labels):

    message = client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=1024,
        system='In the message, you will be given a sentence. Tag the entities in it. Return ONLY a raw JSON object with no extra text or markdown, with this format: {"entities": [{"entity": "word", "type": "tag", "prefix": "word before", "suffix": "word after"}]}',
        messages=[ 
            {
                "role": "user",
                "content": f"Sentence: {sentence}\nLabels: {labels}"
            }        
        ]
    )
    json_text = None

    for block in message.content:
        if block.type == "text":
            json_text = block.text

    json_text = json_text.strip()
    if json_text.startswith("```json"):
        json_text = json_text.removeprefix("```json").removesuffix("```").strip()
    elif json_text.startswith("```"):
        json_text = json_text.removeprefix("```").removesuffix("```").strip()

    try:
      return json.loads(json_text)
    except json.JSONDecodeError:
      return None

    #return json.loads(json_text)

#DSPy model
class ExtractEvent(dspy.Signature):
    """Extract entities from the sentence using the provided allowed labels. Return a json object with this format:
        {"entities": [{"entity": "word", "type": "tag", "prefix": "word before", "suffix": "word after"}]}"""

    sentence = dspy.InputField(desc="The sentence to tag")
    labels = dspy.InputField(desc="The labels you must use")
    json_output = dspy.OutputField(desc="raw JSON output containing entities")

dspy.configure(lm=dspy.LM("anthropic/claude-haiku-4-5"))
tag_generator = dspy.Predict(ExtractEvent)

def tag_with_dspy(sentence, label):

    result = tag_generator(sentence=sentence, labels=label)

    try:
      return json.loads(result.json_output)
    except json.JSONDecodeError:
      return None

#models
PREDICTION_MODELS = {
    "dspy": tag_with_dspy,
    "llm": tag_with_model
    #add more later
}

def prediction(data: gen_Dataset, model: str, filter_invalid_tags: bool) -> PredictionResult:
    tag_fn = PREDICTION_MODELS[model]
    allowed_labels = str(list(data.label2id.keys()))
    valid_labels = {label[2:] if label.startswith(("B-", "I-")) else label for label in data.label2id.keys()}
    valid_labels.discard("O")
  
    y_pred = []
    format_fails = 0
    invalid_tag = 0
    total_predicted_entities = 0

    for token in data.tokens:
        pred_tags = ["O"] * len(token)

        sentence = " ".join(token)
        entities = tag_fn(sentence, allowed_labels)

        if entities is None:
          format_fails += 1
          y_pred.append(pred_tags)
          continue
        
        output = entities.get("entities", [])

        for item in output:
            total_predicted_entities += 1
            entity_text = item["entity"]
            label = item["type"]

            if label == "O":
              continue
              
            base_label = label[2:] if label.startswith(("B-", "I-")) else label

            if base_label not in valid_labels:
              invalid_tag += 1
              if filter_invalid_tags:
                continue

            entity_tokens = entity_text.split()
            for j in range(len(token)):
                if token[j:j+len(entity_tokens)] == entity_tokens:
                    pred_tags[j] = f"B-{base_label}"
                    for k in range(1, len(entity_tokens)):
                        pred_tags[j+k] = f"I-{base_label}"
                    break

        y_pred.append(pred_tags)

    n = len(data.tokens)
    print(f"[{model}] Format fails: {format_fails}/{n} (adherence: {(n - format_fails) / n:.2%})")
    print(f"[{model}] Invalid tags: {invalid_tag}/{total_predicted_entities}")
    
    return PredictionResult(y_pred=y_pred)