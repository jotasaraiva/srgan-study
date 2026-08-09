import os
import shutil
import kagglehub
from pathlib import Path

DATASET_HANDLE = "valdivinosantiago/dl-blindsr-datasets"
SUBFOLDER_REL_PATH = os.path.join("LRInput", "Satellite", "amazonia1")



def download_amazonia1(dest_dir: Path | str):
    # 1. Baixa o dataset inteiro para o cache local do kagglehub.
    #    (kagglehub ainda não suporta baixar só uma subpasta, então
    #    baixamos tudo e filtramos depois.)
    print(f"Baixando dataset '{DATASET_HANDLE}'...")
    cache_path = kagglehub.dataset_download(DATASET_HANDLE)
    print(f"Dataset baixado em: {cache_path}")

    # 2. Localiza a subpasta amazonia1 dentro do cache.
    src = os.path.join(cache_path, SUBFOLDER_REL_PATH)
    if not os.path.isdir(src):
        raise FileNotFoundError(
            f"Subpasta esperada não encontrada em: {src}\n"
            f"Confira a estrutura real com: os.walk('{cache_path}')"
        )

    # 3. Copia apenas as imagens de amazonia1 para dentro de data/, sem apagar
    #    o restante da pasta (que contém este próprio script).
    os.makedirs(dest_dir, exist_ok=True)
    shutil.copytree(src, dest_dir, dirs_exist_ok=True)

    n_files = len(os.listdir(src))
    print(f"Copiado para '{dest_dir}' ({n_files} arquivos).")

    # 4. Apaga o cache inteiro baixado pelo kagglehub (as outras 13 pastas
    #    de domínios diferentes que não usaremos, mais metadados).
    #    O cache do kagglehub fica em ~/.cache/kagglehub por padrão.
    #    Subimos a árvore de 'cache_path' até achar a raiz 'kagglehub'
    #    para apagar o dataset inteiro do cache (não o cache de outros
    #    datasets que porventura já existam).
    cache_root = cache_path
    while os.path.basename(cache_root) != "kagglehub" and os.path.dirname(cache_root) != cache_root:
        cache_root = os.path.dirname(cache_root)

    # Caminho mais seguro: apagar especificamente a pasta do dataset dentro
    # do cache (kagglehub organiza como .../kagglehub/datasets/<owner>/<dataset>/...)
    owner, dataset = DATASET_HANDLE.split("/")
    dataset_cache_dir = os.path.join(cache_root, "datasets", owner, dataset)

    if os.path.isdir(dataset_cache_dir):
        shutil.rmtree(dataset_cache_dir)
        print(f"Cache apagado: {dataset_cache_dir}")
    else:
        # fallback: se a estrutura de pastas for diferente do esperado,
        # avisa em vez de apagar algo às cegas.
        print(
            "Aviso: não encontrei o diretório de cache esperado para apagar "
            f"automaticamente ({dataset_cache_dir}). Apague manualmente se quiser "
            f"liberar espaço, verificando antes o conteúdo de: {cache_root}"
        )

    print("Concluído.")