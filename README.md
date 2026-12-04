# Simulation Neutronique (`simu_neutro`)

Projet Python collaboratif.

## 1. Lier son compte GitHub à son terminal (première configuration)

À faire **une seule fois** sur votre machine avant de récupérer ou d'envoyer du code.

### A. Configurer votre identité Git

Ouvrez votre terminal (WSL / Linux / Mac / Git Bash) et renseignez votre nom et l'adresse e-mail associée à votre compte GitHub :

```
git config --global user.name "Votre Prénom Nom"
git config --global user.email "votre.email@exemple.com"

```

### B. Authentifier votre terminal avec GitHub (choisir l'Option 1 ou l'Option 2)

#### Option 1 : Via GitHub CLI (`gh`) — *le plus rapide*

1. **Installer `gh` (sur Ubuntu / WSL) :**

   ```
   sudo apt update && sudo apt install gh -y
   
   ```

2. **Lancer la connexion :**

   ```
   gh auth login
   
   ```

   * Choisissez **GitHub.com**

   * Choisissez **HTTPS** (ou **SSH**)

   * Choisissez **Login with a web browser**, copiez le code affiché à l'écran, appuyez sur **Entrée**, puis collez le code dans la page navigateur qui s'ouvre pour valider.

#### Option 2 : Via une clé SSH — *méthode standard*

1. **Générer une paire de clés SSH dans le terminal** (appuyez sur **Entrée** à chaque question pour accepter les paramètres par défaut) :

   ```
   ssh-keygen -t ed25519 -C "votre.email@exemple.com"
   
   ```

2. **Afficher et copier votre clé publique** (copiez toute la ligne qui commence par `ssh-ed25519`) :

   ```
   cat ~/.ssh/id_ed25519.pub
   
   ```

3. **Ajouter la clé sur votre compte GitHub :**

   * Allez sur [github.com](https://github.com) > cliquez sur votre photo de profil en haut à droite > **Settings**.

   * Dans le menu de gauche, cliquez sur **SSH and GPG keys** > **New SSH key**.

   * Donnez un titre (ex. `Mon PC`), collez la clé publique et cliquez sur **Add SSH key**.

4. **Tester la connexion SSH** (tapez `yes` si on vous demande de confirmer) :

   ```
   ssh -T git@github.com
   
   ```

   *(Vous devez voir : `Hi VotrePseudo! You've successfully authenticated...`)*

## 2. Récupérer le projet (première installation)

1. Accepter l'invitation de collaboration reçue par e-mail ou directement sur GitHub.

2. Ouvrir votre terminal à l'endroit où vous souhaitez enregistrer le projet.

3. Cloner le dépôt (choisir la commande correspondant à votre méthode d'authentification) et entrer dans le dossier :

   * **En HTTPS (si vous avez utilisé l'Option 1) :**

     ```
     git clone https://github.com/Astr0Tek/simu_neutro.git
     cd simu_neutro
     
     ```

   * **En SSH (si vous avez utilisé l'Option 2) :**

     ```
     git clone git@github.com:Astr0Tek/simu_neutro.git
     cd simu_neutro
     
     ```

## 3. Mettre à jour son dossier local avec les nouveautés

À faire **systématiquement avant de commencer à coder** pour récupérer les dernières avancées de l'équipe et éviter les conflits :

```
git pull origin main

```

## 4. Ajouter et envoyer son travail

1. **Vérifier l'état des fichiers modifiés ou créés :**

   ```
   git status
   
   ```

2. **Ajouter ses fichiers** (choisir l'une des deux options) :

   * Ajouter **tous** les fichiers modifiés ou créés :

     ```
     git add .
     
     ```

   * Ou ajouter **uniquement un fichier précis** :

     ```
     git add nom_du_fichier.py
     
     ```

3. **Enregistrer l'étape (commit) avec un message clair décrivant le travail :**

   ```
   git commit -m "Ajout du calcul de flux neutronique"
   
   ```

4. **Envoyer le travail sur GitHub :**

   ```
   git push origin main
   
   ```

## 5. Bonnes pratiques pour travailler à deux

* **Toujours faire `git pull origin main` avant de coder** et avant de faire un `git push`.

* **Ne pas envoyer les fichiers temporaires Python** (`__pycache__/`, `venv/`, etc.) : ils sont ignorés automatiquement par le fichier `.gitignore`.

* **Faire des petits commits réguliers** plutôt qu'un seul gros envoi à la fin.