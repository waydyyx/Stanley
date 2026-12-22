# Stanley — assistant personnel multimodal

> Inspiré de l'idée d'un JARVIS personnel : voix (français), vision par webcam,
> gestes, interface futuriste 2D/3D, mémoire et outils — en priorité avec des
> briques gratuites et locales.

Le prompt maître d'origine est conservé dans [`docs/prompt/`](docs/prompt/).

## État d'avancement

| Étape | Contenu | État |
|---|---|---|
| 0 | Mise en place : dépôt, Python 3.12 (uv), modèles, vérification caméra/micro | ✅ Terminée |
| 1 | **Gestes fiables** : main ouverte → ouvre le menu, pincement → sélectionne, poing / main retirée → ferme | ✅ Terminée (à valider par vos essais réels) |
| 2 | **Assistant vocal** : Espace push-to-talk, wake word « Stanley » (Vosk), transcription locale Whisper, cerveau Groq → Gemini → Ollama (qwen3.5:9b), voix Piper, mémoire SQLite, actions sûres + confirmations | ✅ Terminée (à valider ensemble) |
| 3 | Vision active : caméra orientable, « qu'est-ce que tu vois ? » | ⏳ |
| 4 | Interface 3D immersive | ⏳ |
| 5 | Outils code / 3D / personnalisation de sites avec validation | ⏳ |
| 6 | Mémoire avancée et auto-amélioration encadrée | ⏳ |

## Les gestes (étape 1)

| Geste | Effet | Réglage par défaut |
|---|---|---|
| **Main ouverte** (≥ 4 doigts tendus, paume face caméra, maintenue ~180 ms) | Ouvre le menu | 150–250 ms de confirmation |
| **Pincement** (pouce + index, distance normalisée par la taille de la main, maintenu ~150 ms) | Sélectionne l'élément pointé du menu | Entrée < 0,28 · Sortie > 0,38 (hystérésis) |
| **Poing fermé** (maintenu ~250 ms) | Ferme le menu | |
| **Main retirée du cadre** | Ferme le menu | Après 1,2 s sans main |

- Curseur : l'index pointe l'élément (à 50–80 cm de la caméra).
- Aucune image n'est enregistrée sur disque : l'aperçu est annoté en mémoire puis jeté.
- La caméra n'est jamais stockée en clair ; seuls des réglages et journaux texte existent dans `data/`.
- Secours : la souris et le clavier restent utilisables (bouton « Fermer » / touche `Échap`).

## Prérequis

- Windows 11, Python 3.12 (installé et géré par `.venv`), Node.js 20+ (pour reconstruire l'UI).
- Une webcam et un micro (testé avec EMEET PIXY).
- [uv](https://docs.astral.sh/uv/) pour la gestion Python (déjà installé dans cet environnement).

## Installation (déjà faite)

```powershell
# Dépendances Python
uv sync

# Dépendances et build de l'interface
cd ui
npm.cmd install
npm.cmd run build
```

Le modèle de détection de main est dans `models/hand_landmarker.task` ; il est
retéléchargeable avec `.venv\Scripts\python.exe scripts\telecharger_modeles.py`.

## Lancer Stanley

Double-cliquer sur `stanley.cmd` ou, depuis un terminal :

```powershell
.\stanley.cmd
```

Options utiles :

```powershell
.\stanley.cmd --no-window        # serveur seul + API (http://127.0.0.1:8765)
.\stanley.cmd --port 8766        # changer de port
```

Au lancement, une fenêtre « Stanley » s'ouvre : scène 3D réactive, cadres du
menu, panneau Diagnostic (aperçu caméra, confiance, pincement, doigts, seuils).

## Tester les gestes (protocole guidé)

```powershell
.venv\Scripts\python.exe scripts\test_gestes.py
```

Le script vous guide par des bips : repos (faux déclenchements), main ouverte,
pincement, poing, main retirée. Il écrit un rapport Markdown dans
`data/rapports/rapport-gestes-AAAAMMJJ-HHMMSS.md` et affiche un verdict
`CONFORME` / `NON CONFORME` par rapport aux seuils : détection ≥ 95 %,
faux déclenchements < 1/min, cadence ≥ 24 analyses/s, traitement < 100 ms.
Voir le détail dans [`docs/protocole-test-gestes.md`](docs/protocole-test-gestes.md).

## L'assistant vocal (étape 2)

Trois façons de parler à Stanley :

| Moyen | Comment | Notes |
|---|---|---|
| **Push-to-talk** | Maintenir <kbd>Espace</kbd> (ou le bouton micro) pendant que vous parlez | Toujours disponible, le plus fiable |
| **Wake word** | Dire « Stanley » puis parler | Hors-ligne via Vosk ; active l'écoute automatique (bip d'accusé), fin sur silence |
| **Écrire** | Champ texte du panneau « Assistant vocal » | Réponse parlée si la voix est activée |

Actions comprises en local (instantané, sans LLM) : « quelle heure », « on est
quel jour », « prends une note … », « mes notes », « supprime mes notes »
(confirmation demandée), « ouvre / ferme le menu ». Tout le reste part dans la
chaîne LLM **Groq → Gemini → Ollama** (bascule automatique en cas d'indisponibilité).

Vérification bout-en-bout de la chaîne vocale (micro → transcription →
assistant → synthèse), Stanley fermé :

```powershell
.venv\Scripts\python.exe scripts\verifier_voix.py
```

Confidentialité : la transcription (faster-whisper), le wake word (Vosk) et la
voix (Piper) sont 100 % locaux. Seul le **texte** de votre question, si elle
n'est pas une intention locale, est envoyé au fournisseur LLM choisi.

## Tests automatiques

```powershell
.venv\Scripts\python.exe -m pytest -q
```

## Configuration

- **Seuils gestuels** : modifiables en direct dans le panneau Diagnostic de
  l'interface (pincement entrée/sortie, paume exigée, inversion gauche/droite)
  puis sauvegardés dans `data/prefs.json`.
- **Clés d'API** : à placer dans `.env` à la racine (fichier ignoré par git,
  jamais affiché ni journalisé). Modèle fourni dans `.env.example` :

```dotenv
GROQ_API_KEY=...
GEMINI_API_KEY=...          # optionnel (secours gratuit)
OLLAMA_URL=http://127.0.0.1:11434
OLLAMA_MODEL=llama3.1:8b    # optionnel (secours local)
PICOVOICE_ACCESS_KEY=...    # étape 2, wake word « Stanley »
```

> ⚠️ Ne collez jamais vos clés dans une conversation. Ajoutez-les vous-même
> dans `C:\Projet\dydy\.env`.

### Chaîne LLM gratuite (étape 2)

Ordre par défaut : **Groq → Gemini → Ollama** (bascule automatique si un
fournisseur est indisponible, limité ou sans clé). Modèles par défaut :
`openai/gpt-oss-120b` (Groq), `gemini-3.5-flash-lite` (Google AI Studio),
`qwen3.5:9b` (Ollama local). Les paliers gratuits de Groq et Gemini suffisent
largement pour un usage personnel ; en cas de dépassement, Stanley continue
avec le fournisseur suivant.

Autres alternatives gratuites possibles : OpenRouter (modèles `:free`),
Cerebras, Mistral (La Plateforme), Hugging Face Inference. Elles pourront être
ajoutées comme fournisseurs si besoin.

Tester les fournisseurs (sans jamais afficher les clés) :

```powershell
.venv\Scripts\python.exe scripts\tester_llm.py
```

### Ollama (LLM local, 100 % gratuit et hors ligne)

Ollama est installé (`ollama 0.40.25`, service local sur
`http://127.0.0.1:11434`). Deux modèles sont téléchargés :

| Modèle | Taille | VRAM | Débit (RTX 3080) | Remarque |
|---|---|---|---|---|
| **`qwen3.5:9b`** (par défaut) | 6,6 Go | ~5,6 Go, 100 % GPU | ~86–90 jetons/s | Le plus récent et le plus juste ; vision, outils, 256K de contexte |
| `qwen3:8b` | 5,2 Go | ~5,6 Go, 100 % GPU | ~87–109 jetons/s | Alternative légère, un peu moins fiable en raisonnement |

La RTX 3080 (10 Go) ne peut pas charger entièrement les modèles 27B/35B
(~17–22 Go) : ils déborderaient en RAM système et seraient bien plus lents.
`qwen3.5:9b` est le meilleur compromis puissance / vitesse / place disponible.

Commandes utiles (un nouveau terminal) :

```powershell
ollama list                 # modèles installés
ollama pull qwen3.5:9b      # (re)télécharger le modèle par défaut
ollama run qwen3.5:9b       # discuter avec le modèle en ligne de commande
ollama ps                   # voir ce qui tourne (GPU/CPU)
```

Stanley détecte Ollama automatiquement : dès que `OLLAMA_MODEL` est défini
(valeur par défaut dans `.env` : `qwen3.5:9b`) et que le service répond, il
l'utilise en repli. La réflexion interne (« thinking ») est désactivée par
défaut pour la réactivité (`OLLAMA_THINK=1` pour la réactiver), et le modèle
reste en VRAM 30 min entre deux échanges. Aucune clé ni facture.

Comparer les modèles installés :

```powershell
.venv\Scripts\python.exe scripts\benchmark_ollama.py
```

### Résolution caméra

Rester en **640×480 ou 720p à 30 ips** : le modèle de gestes MediaPipe
retravaille l'image en 224×224, donc le 4K n'apporte aucune précision et
ralentit tout (décodage, aperçu, latence). Le 1080p/60 ips produit deux fois
plus d'images que la cadence d'analyse utile (~30/s) et consomme CPU et bande
passante USB pour rien.

## Architecture (résumé)

```
src/stanley/
  __main__.py        lancement (uvicorn + fenêtre pywebview)
  config.py          réglages Pydantic + prefs.json + .env
  bus.py             bus d'événements thread-safe
  controller.py      logique du menu (ouvrir / sélectionner / fermer)
  server.py          API FastAPI + WebSocket + notes + chat + aperçu MJPEG
  vision/            capture → MediaPipe HandLandmarker → features → gestes → overlay
  audio/             micro 48 kHz, push-to-talk, wake word (Vosk/Porcupine),
                     STT faster-whisper, TTS Piper, service vocal complet
  brain/             assistant.py (intentions locales + orchestrateur)
                     llm/ (chaîne Groq → Gemini → Ollama)
  memory/            SQLite : historique de conversation + notes
  tools/ security/   (étapes suivantes) outils et garde-fous
ui/                  interface Vite + TypeScript + Three.js
scripts/             téléchargement modèles, diagnostic matériel, test gestes,
                     vérification voix, tests LLM, benchmark Ollama
tests/unit/          tests pytest (features, gestes, contrôleur, mémoire,
                     orchestrateur, audio)
```

## Confidentialité

- Traitement caméra 100 % local (MediaPipe sur CPU) ; aucune image conservée.
- Les journaux (`data/logs/`) ne contiennent que des événements texte.
- Étape 2 : le son est traité localement pour le réveil ; seule la requête
  texte jugée nécessaire partira vers le fournisseur LLM choisi.

## Dépannage

| Problème | Piste |
|---|---|
| Caméra noire / inaccessible | Fermer les autres apps utilisant la caméra, puis « Redémarrer la caméra » dans l'UI ou `POST /api/camera/restart` |
| Geste peu détecté | Mettre la **paume face caméra**, à 50–80 cm, éclairage correct ; ajuster « Entrée » du pincement dans Diagnostic |
| Main gauche/droite inversée | Cocher « Inverser gauche/droite » dans Diagnostic |
| `npm` bloqué par PowerShell | Utiliser `npm.cmd` (scripts `.ps1` bloqués par la stratégie d'exécution) |
| `import stanley` introuvable | `uv sync --reinstall-package stanley` |
| Port 8765 occupé | `.\stanley.cmd --port 8766` |

## Suite prévue (étape 2)

Wake word hors-ligne « Stanley » (Porcupine, compte gratuit, repli Vosk FR) +
touche Espace en push-to-talk ; transcription locale `faster-whisper` ;
orchestrateur LLM Groq → Gemini → Ollama ; synthèse vocale locale Piper ;
mémoire SQLite ; confirmation obligatoire avant toute action sensible.
