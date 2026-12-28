# Numi-Vision training data

The first training milestone is a clean, licensed image/caption dataset. The inference service uses the FLUX.2 [klein] 4B Base checkpoint; the initial fine-tuning path will be LoRA so the full foundation checkpoint does not need to be rewritten.

## Dataset layout

~~~text
my-dataset/
├── metadata.jsonl
└── images/
    ├── 000001.jpg
    └── 000002.jpg
~~~

Each line in \`metadata.jsonl\` is one JSON object:

~~~json
{"file_name":"images/000001.jpg","text":"A documentary-style photograph of a small fishing boat at dawn."}
~~~

Use only images whose licenses permit the intended training and commercial use. Keep source URLs, license identifiers, creator attribution and collection dates in a separate provenance file; do not discard that information after downloading a dataset. Exclude private images and images of identifiable people unless the necessary rights and permissions are clear.

## Validate

From the \`python/\` directory:

~~~bash
python training/validate_dataset.py /path/to/my-dataset
~~~

The validator checks the JSONL structure, captions, path traversal, duplicate files, image readability and minimum dimensions. It does not establish copyright ownership or dataset quality.

## Training status

The LoRA training loop is intentionally not included in this first server commit. Before implementing it, pin the Diffusers training example to the chosen FLUX.2 klein Base revision and decide the dataset size, training GPU and validation set. Do not describe the model as fine-tuned until a trained adapter has been evaluated and published separately from the original base checkpoint.
