# Numi-Vision — entrenamiento fotográfico

Este repositorio entrena un **adaptador LoRA** para personalizar FLUX.2 Klein Base 4B. No entrena 4.000 millones de parámetros desde cero. El modelo base ya genera imágenes; el adaptador aprende una identidad visual fotográfica de Numi-Vision conservando el conocimiento general del checkpoint.

## Diseño

- Base: \`black-forest-labs/FLUX.2-klein-base-4B\` (Apache 2.0).
- Método: DreamBooth/LoRA oficial de Hugging Face Diffusers para FLUX.2 Klein.
- Entrenables: matrices LoRA; el modelo base permanece congelado.
- Framework: PyTorch + CUDA, Accelerate, Diffusers y PEFT.
- Dataset: Hugging Face ImageFolder con columnas \`image\` y \`text\`.
- Artefacto: \`pytorch_lora_weights.safetensors\`, configuración, manifiesto y muestras.
- Trigger: \`NUMIPHOTOREAL\`.

Se descarga el script oficial \`train_dreambooth_lora_flux2_klein.py\` en tiempo de ejecución para evitar mantener una copia obsoleta.

## Datos

Para un adaptador fotográfico general, empieza con **1.000–5.000 fotografías** variadas, de alta calidad y con derechos claros para entrenamiento y uso previsto. El validador permite 100 como mínimo técnico para pruebas, no como recomendación de calidad.

Distribución inicial: 25% retratos/documental, 20% naturaleza/fauna/paisajes, 20% arquitectura/ciudades, 15% productos/objetos, 10% comida/macro y 10% escenas nocturnas/deportes. Evita que una categoría domine. Elimina duplicados, marcas de agua, compresión fuerte, texto incrustado y series casi idénticas. No extraigas imágenes indiscriminadamente; verifica licencias y permisos. No uses imágenes privadas ni fotografías de personas identificables sin los permisos necesarios.

Estructura:

\`\`\`text
dataset/
  images-source/
    portrait-001.jpg
    portrait-001.txt
    city-001.webp
    city-001.txt
  provenance.csv
\`\`\`

El CSV requiere una fila por imagen:

\`\`\`csv
path,source_url,creator,license,rights_basis
portrait-001.jpg,self-created,Numination,owned,owned
\`\`\`

Valores válidos de \`rights_basis\`: \`owned\`, \`licensed\`, \`public-domain\`, \`permission\`. El ejemplo es ilustrativo: no declares una licencia que no tengas. Guarda comprobantes y términos originales.

### Captions

Describe contenido visible: sujeto, acción, entorno, encuadre, punto de vista y luz. El trigger se añade automáticamente.

Correcto: \`A woman reading beside a large window, medium portrait, three-quarter view, bookshelf in the background.\`

Incorrecto: \`An ultra-perfect masterpiece, best quality, 8K, stunning, award-winning.\`

Para aprender estética fotográfica, describe principalmente el contenido, no repitas adjetivos de estilo en cada caption. Así el trigger aprende una tendencia visual y las palabras siguen controlando la escena.

## GPU y dependencias

Usa Linux o Colab con GPU NVIDIA. Para empezar a 1024 px, apunta a 24 GB de VRAM; la memoria exacta depende de GPU, resolución, versiones y optimizaciones. No entrenes en teléfono Android ni en CPU normal.

Instala primero PyTorch con CUDA compatible con el driver desde https://pytorch.org/get-started/locally/ y después:

\`\`\`bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[gpu,training,dev]"
accelerate config default
hf auth login
\`\`\`

Comprueba CUDA:

\`\`\`bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
\`\`\`

Asegúrate de haber revisado los términos y tener acceso al checkpoint.

## Preparar y subir dataset privado

El validador comprueba archivos legibles, resolución mínima, captions, duplicados y procedencia. No certifica por sí solo la validez legal de una licencia.

\`\`\`bash
python -m training.prepare_dataset \
  --source ./dataset/images-source \
  --provenance ./dataset/provenance.csv \
  --output ./dataset/numi-vision-ready \
  --trigger-word NUMIPHOTOREAL \
  --min-edge 512
\`\`\`

Revisa \`manifest.jsonl\`, \`metadata.jsonl\` y \`PROVENANCE.md\`. Luego súbelo como dataset privado:

\`\`\`bash
python -m training.prepare_dataset \
  --source ./dataset/images-source \
  --provenance ./dataset/provenance.csv \
  --output ./dataset/numi-vision-ready \
  --trigger-word NUMIPHOTOREAL \
  --min-edge 512 \
  --push-to-hub \
  --repo-id TU_USUARIO/numi-vision-photographic
\`\`\`

El segundo comando requiere un directorio de salida vacío y sube las imágenes a Hugging Face con visibilidad privada.

## Entrenar

\`\`\`bash
export DATASET_ID="TU_USUARIO/numi-vision-photographic"
export MODEL_ID="black-forest-labs/FLUX.2-klein-base-4B"
export OUTPUT_DIR="./artifacts/numi-vision-photo-lora"
export MAX_TRAIN_STEPS=1500
export RESOLUTION=1024
export LEARNING_RATE=5e-5
export RANK=16
bash training/train_lora.sh
\`\`\`

Configuración inicial: resolución 1024 px con aspect-ratio buckets; batch por GPU 1; gradient accumulation 4; mixed precision BF16; gradient checkpointing y latents cacheados; LoRA rank/alpha 16/16; learning rate 5e-5 y warmup 100 pasos; checkpoint cada 250 pasos, máximo tres; 1.500 pasos iniciales.

Es un punto de partida, no garantía de calidad ni valor universal. Si aparecen sobreajuste, pérdida de diversidad o artefactos, detén y compara checkpoints anteriores. No selecciones automáticamente el último checkpoint ni uses la loss como única métrica.

Para reanudar conserva el mismo \`OUTPUT_DIR\`; el script usa \`--resume_from_checkpoint=latest\`. No borres \`checkpoint-*\` durante el entrenamiento.

## Evaluación

Usa prompts no incluidos en el entrenamiento y compara base/adaptador con la misma semilla:

\`\`\`bash
python training/evaluate_lora.py \
  --adapter ./artifacts/numi-vision-photo-lora \
  --prompts training/eval_prompts.txt \
  --output ./artifacts/evaluation \
  --steps 50 --width 1024 --height 1024
\`\`\`

Revisa pares \`*_base.png\` y \`*_numi.png\`. Evalúa fidelidad al prompt, composición, anatomía, geometría, texturas, materiales, iluminación, reflejos, artefactos y diversidad entre escenas. No publiques solo porque la loss baje: guarda el checkpoint que gane la evaluación visual y registra prompts, semillas y configuración.

## Publicación y producción

Publica el adaptador en un repositorio de modelo separado y versionado, no dentro de la app. Incluye pesos LoRA y SHA256, modelo base y revisión exacta, configuración/commit del trainer, resumen de licencias, prompts de evaluación, muestras y limitaciones. No publiques el dataset si las licencias no permiten redistribución. No confundas el checkpoint FLUX base con pesos entrenados por Numination.

La API carga primero el modelo base y luego el adaptador LoRA aprobado. El backend elige la versión estable; los clientes no descargan pesos directamente. Mantén entrenamiento separado de inferencia.

## Colab sin notebook

No se añade ningún \`.ipynb\`. En Colab con GPU, clona el repositorio, instala PyTorch CUDA compatible, ejecuta los comandos de las secciones anteriores en celdas y guarda \`OUTPUT_DIR\` en almacenamiento persistente para no perder checkpoints.

## Referencias

- https://github.com/huggingface/diffusers/blob/main/examples/dreambooth/README_flux2.md
- https://github.com/huggingface/diffusers/blob/main/examples/dreambooth/train_dreambooth_lora_flux2_klein.py
- https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B
