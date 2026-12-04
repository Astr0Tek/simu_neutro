# Simulation Neutronique (`simu_neutro`)

Projet Python collaboratif.

---

## 1. Récupérer le projet (première installation)

1. Accepter l'invitation de collaboration reçue par e-mail ou directement sur GitHub.
2. Ouvrir un terminal (WSL / Linux / Mac / Git Bash) à l'endroit où vous souhaitez enregistrer le projet.
3. Cloner le dépôt et entrer dans le dossier :

```bash
git clone https://github.com/Astr0Tek/simu_neutro.git
cd simu_neutro
```

---

## 2. Mettre à jour son dossier local avec les nouveautés

À faire **systématiquement avant de commencer à coder** pour récupérer les dernières avancées de l'équipe et éviter les conflits :

```bash
git pull origin main
```

---

## 3. Ajouter et envoyer son travail

1. **Vérifier l'état des fichiers modifiés ou créés :**
   ```bash
   git status
   ```

2. **Ajouter ses fichiers** (choisir l'une des deux options) :
   * Ajouter **tous** les fichiers modifiés ou créés :
     ```bash
     git add .
     ```
   * Ou ajouter **uniquement un fichier précis** :
     ```bash
     git add nom_du_fichier.py
     ```

3. **Enregistrer l'étape (commit) avec un message clair décrivant le travail :**
   ```bash
   git commit -m "Ajout du calcul de flux neutronique"
   ```

4. **Envoyer le travail sur GitHub :**
   ```bash
   git push origin main
   ```

---

## 4. Bonnes pratiques pour travailler à deux

* **Toujours faire `git pull origin main` avant de coder** et avant de faire un `git push`.
* **Ne pas envoyer les fichiers temporaires Python** (`__pycache__/`, `venv/`, etc.) : ils sont ignorés automatiquement par le fichier `.gitignore`.
* **Faire des petits commits réguliers** plutôt qu'un seul gros envoi à la fin.