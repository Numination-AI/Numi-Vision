# Numi-Vision fine-tuning

The current generation runtime uses the published FLUX.2 [klein] 4B Base foundation checkpoint. It already generates images from text; it does not need to be trained from scratch before first inference.

To create Numination-specific weights, the next training milestone is a LoRA adapter based on the official Diffusers FLUX.2 Klein training implementation:

https://github.com/huggingface/diffusers/tree/main/examples/dreambooth

Before training, prepare a dataset with clear rights for model training and the intended use. Keep provenance records for each source, including creator, source URL, license and collection date. Exclude private images or identifiable people without the necessary permissions.

A model release is not complete until it includes:
- the exact base model revision;
- LoRA training configuration and reproducible command;
- training dataset provenance and license summary;
- held-out validation prompts and generated samples;
- adapter weights and checksum;
- limitations and known failure cases.

Do not describe the base FLUX checkpoint as Numi-trained, and do not claim a custom adapter exists until an actual training run has completed and been evaluated.
