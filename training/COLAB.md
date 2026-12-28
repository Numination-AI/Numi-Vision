# Numi-Vision — ejecutar entrenamiento en Google Colab

No necesitas un archivo `.ipynb` en el repositorio. Abre un cuaderno nuevo en [Google Colab](https://colab.research.google.com/), selecciona **Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU** y pega las celdas de abajo en orden.

## Antes de empezar

- Una GPU NVIDIA con **24 GB de VRAM o más** es el objetivo recomendado para la configuración de 1024 px. Una T4 de 16 GB puede quedarse sin memoria; no se garantiza que funcione.
- Acepta los términos y comprueba que tu cuenta de Hugging Face tiene acceso a `black-forest-labs/FLUX.2-klein-base-4B`.
- Prepara un dataset propio o con licencia/permiso explícito. No uses fotos privadas ni imágenes de personas identificables sin autorización.
- Cada imagen debe tener un archivo de caption con el mismo nombre y extensión `.txt`; también debe existir `provenance.csv`.
- El validador exige al menos 100 imágenes para pruebas. Para un adaptador fotográfico general, el objetivo orientativo es 1.000–5.000 imágenes variadas.

Estructura en Google Drive:

```text
MyDrive/NumiVisionDataset/
├── images-source/
│   ├── foto-001.jpg
│   ├── foto-001.txt
│   ├── foto-002.webp
│   └── foto-002.txt
└── provenance.csv
```

El CSV debe tener estas columnas exactas:

```csv
path,source_url,creator,license,rights_basis
foto-001.jpg,self-created,Numination,owned,owned
foto-002.webp,https://sitio-de-origen/imagen,Autor,CC-BY-4.0,licensed
```

Usa datos reales; no copies las filas ilustrativas si no describen tus imágenes. `rights_basis` acepta `owned`, `licensed`, `public-domain` o `permission`.

## Celda 1 — GPU y montaje de Drive

```python
from google.colab import drive
drive.mount("/content/drive")

import torch
if not torch.cuda.is_available():
    raise RuntimeError("Activa una GPU en Entorno de ejecución > Cambiar tipo > GPU")

gpu = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
print(f"GPU: {gpu} | VRAM: {vram_gb:.1f} GB")
if vram_gb < 24:
    print("ADVERTENCIA: menos de 24 GB. El entrenamiento a 1024 px puede fallar por falta de VRAM.")
```

## Celda 2 — Clonar el repositorio

```bash
%cd /content
!git clone https://github.com/Numination-AI/Numi-Vision.git
%cd /content/Numi-Vision
```

## Celda 3 — Dependencias

Colab ya suele traer PyTorch con CUDA. Esta celda conserva esa instalación y añade las dependencias del proyecto.

```bash
!python -m pip install --upgrade pip
!python -m pip install -e ".[training]"
!python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'ninguna')"
```

## Celda 4 — Autenticación Hugging Face

Pega el token en el cuadro oculto. No lo escribas directamente en una celda ni lo publiques.

```python
from getpass import getpass
from huggingface_hub import login

hf_token = getpass("Hugging Face token (input oculto): ")
login(token=hf_token, add_to_git_credential=False)
del hf_token
```

## Celda 5 — Validar y preparar las fotografías

Ajusta las rutas si guardaste el dataset en otra carpeta.

```bash
%cd /content/Numi-Vision
!python -m training.prepare_dataset \
  --source "/content/drive/MyDrive/NumiVisionDataset/images-source" \
  --provenance "/content/drive/MyDrive/NumiVisionDataset/provenance.csv" \
  --output "/content/numi-vision-ready" \
  --trigger-word NUMIPHOTOREAL \
  --min-edge 512
```

Si falla, corrige el archivo indicado por el validador. No subas el dataset hasta revisar `manifest.jsonl` y `PROVENANCE.md`.

## Celda 6 — Subir dataset privado a Hugging Face

Cambia el identificador por uno de tu propiedad. Se crea como dataset privado.

```python
import os\nos.environ["DATASET_ID"] = "TU_USUARIO/numi-vision-photographic"
```

```bash
!python -m training.upload_dataset \
  --dataset-dir "/content/numi-vision-ready" \
  --repo-id "$DATASET_ID"
```

## Celda 7 — Configurar entrenamiento

Cambia `TU_USUARIO` por tu usuario real de Hugging Face. Usa `bf16` en GPUs compatibles (por ejemplo L4/A100); si la GPU no admite BF16, prueba `fp16`. La VRAM sigue siendo el límite principal.

```python
import os, torch

os.environ["MODEL_ID"] = "black-forest-labs/FLUX.2-klein-base-4B"
os.environ["DATASET_ID"] = "TU_USUARIO/numi-vision-photographic"
os.environ["OUTPUT_DIR"] = "/content/drive/MyDrive/NumiVisionRuns/photo-lora"
os.environ["MAX_TRAIN_STEPS"] = "1500"
os.environ["RESOLUTION"] = "1024"
os.environ["LEARNING_RATE"] = "5e-5"
os.environ["RANK"] = "16"
os.environ["TRIGGER_WORD"] = "NUMIPHOTOREAL"
os.environ["MIXED_PRECISION"] = "bf16" if torch.cuda.is_bf16_supported() else "fp16"

print("Precisión:", os.environ["MIXED_PRECISION"])
print("Salida persistente:", os.environ["OUTPUT_DIR"])
```

## Celda 8 — Entrenar

Esta celda instala el trainer oficial de Diffusers desde su repositorio y comienza el ajuste LoRA. Mantén la sesión activa y no borres la carpeta de checkpoints.

```bash
%cd /content/Numi-Vision
!bash training/train_lora.sh
```

Los checkpoints y el adaptador final quedan en Google Drive en `MyDrive/NumiVisionRuns/photo-lora`. Si Colab desconecta la sesión, vuelve a ejecutar las celdas de montaje, clonación, dependencias, autenticación y configuración con el mismo `OUTPUT_DIR` para reanudar desde el último checkpoint disponible.

## Celda 9 — Evaluar base contra Numi-Vision

```bash
%cd /content/Numi-Vision
!python training/evaluate_lora.py \
  --adapter "/content/drive/MyDrive/NumiVisionRuns/photo-lora" \
  --prompts "training/eval_prompts.txt" \
  --output "/content/drive/MyDrive/NumiVisionRuns/evaluation" \
  --steps 50 --width 1024 --height 1024
```

Abre la carpeta `MyDrive/NumiVisionRuns/evaluation` y compara cada par `*_base.png` / `*_numi.png` con la misma semilla.

## Qué produce

- Adaptador LoRA en formato Safetensors y su configuración.
- Checkpoints intermedios para reanudar.
- Imágenes de validación y comparación base/adaptador.

**Importante:** esto ajusta un LoRA sobre FLUX.2 Klein Base 4B; no entrena un modelo fundacional de 4.000 millones de parámetros desde cero. El repositorio no contiene pesos entrenados por Numination hasta que completes el entrenamiento. La calidad depende de los derechos, variedad, captions, GPU y evaluación del dataset.
