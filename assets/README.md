# Asset setup

Assets are resolved from this directory by default. Use `FLATLAB_ASSETS` to select a different asset root.

Download the simulation assets and flat-object assets from Hugging Face. Isaac Sim supplies `OmniPBR.mdl`.

Expected layout:

```text
assets/
├── robots/
│   └── franka/franka.usd
├── scene/
│   └── default_environment/default_environment.usd
├── table/
│   └── willow/wood.usd
└── Flat_Object/
    └── Flat-Object-Assets/
        ├── Book/Book1/simready_usd/Book1.usd
        └── ...
```

Download the 104 flat-object assets from [Hugging Face](https://huggingface.co/datasets/Hwsss/FlatLab-Asset):

```bash
python -m pip install -U huggingface_hub
hf download Hwsss/FlatLab-Asset FlatLab-Simulation-Assets.zip \
  --repo-type dataset --local-dir assets
unzip assets/FlatLab-Simulation-Assets.zip -d assets
hf download Hwsss/FlatLab-Asset Flat-Object-Assets.zip \
  --repo-type dataset \
  --local-dir assets/Flat_Object
unzip assets/Flat_Object/Flat-Object-Assets.zip -d assets/Flat_Object
```

Keep the published folder and file names, including uppercase letters, so relative USD references resolve. The loader also accepts archives that extract category folders directly into `assets/Flat_Object/`.
