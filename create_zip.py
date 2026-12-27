import zipfile
import os

def zip_project():
    zip_name = "BrandPulse_AI_Livrable.zip"
    
    # Liste stricte des fichiers et dossiers requis (exclut le gros dossier venv et .git)
    targets = [
        "app.py",
        "preprocessing.py",
        "train_models.py",
        "rapport_performances.md",
        "README.md",
        "requirements.txt",
        "notebooks",
        "models",
        "data"
    ]
    
    print(f"Création de l'archive {zip_name} en cours...")
    
    with zipfile.ZipFile(zip_name, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for target in targets:
            if os.path.exists(target):
                if os.path.isdir(target):
                    for root, dirs, files in os.walk(target):
                        # On ignore les fichiers temporaires
                        if ".ipynb_checkpoints" in root or "__pycache__" in root: 
                            continue
                        for file in files:
                            file_path = os.path.join(root, file)
                            zipf.write(file_path, file_path)
                            print(f" Ajouté : {file_path}")
                else:
                    zipf.write(target, target)
                    print(f" Ajouté : {target}")
            else:
                print(f" Attention : {target} introuvable.")
                
    print(f"\n✅ SUCCÈS ! Le fichier {zip_name} est prêt et ultra-léger (il ne contient que l'essentiel pour le jury).")

if __name__ == "__main__":
    zip_project()
