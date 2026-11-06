# Drone : PID vs LQR

[![CI](https://github.com/zito7/drone-control-pid-lqr/actions/workflows/ci.yml/badge.svg)](https://github.com/zito7/drone-control-pid-lqr/actions/workflows/ci.yml)
[![Démo Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://drone-control-pid-lqr-bqu2n7ak5gog33yfndbhxn.streamlit.app/)

Simulateur de quadrirotor en Python qui compare trois lois de commande sous perturbations : un **PID en cascade**, un **LQR** (régulateur linéaire quadratique) et un **LQI** (LQR avec action intégrale). La dynamique est non linéaire, les rotors saturent, le vent souffle par rafales et la commande est numérique à 200 Hz. Une interface Streamlit permet de régler les gains et de voir les drones voler côte à côte.

> *EN — Planar quadrotor simulator comparing cascaded PID, LQR and LQI control under wind gusts, with nonlinear dynamics, rotor saturation and a 200 Hz digital controller. Validated against analytic solutions; interactive Streamlit app with animation.*

C'est le troisième volet de mon portfolio, après le [simulateur de trajectoire de fusée](https://github.com/zito7/rocket-trajectory-sim) et l'[outil de mécanique orbitale](https://github.com/zito7/orbital-mechanics-tool) : trajectoire → orbite → **contrôle**.

**▶️ [Essayer la démo en ligne](https://drone-control-pid-lqr-bqu2n7ak5gog33yfndbhxn.streamlit.app/)** : réglez les gains et regardez les trois drones voler.

[![Interface Streamlit](docs/app.png)](https://drone-control-pid-lqr-bqu2n7ak5gog33yfndbhxn.streamlit.app/)

## Démarrage rapide

```bash
git clone https://github.com/zito7/drone-control-pid-lqr
cd drone-control-pid-lqr
pip install -e ".[dev]"

streamlit run streamlit_app.py      # interface interactive avec animation
python -m drone_control --plot docs # compare les contrôleurs sur chaque scénario
pytest
```

## Résultats

Avec les réglages par défaut (drone de 1 kg, poussée/poids de 2) :

| Scénario | Indicateur | PID en cascade | LQR | LQI |
|---|---|---|---|---|
| **Échelon** (2 m latéral, 1 m vertical) | dépassement / temps de réponse à 2 % | 3,5 % / 5,6 s | **0 % / 1,7 s** | 2,3 % / 2,0 s |
| **Vent constant** (5 m/s) | erreur finale | **0** | 0,157 m | **0** |
| **Rafale** 1 − cos (8 m/s, 2 s) | écart maximal | 0,33 m | 0,21 m | **0,17 m** |
| **Cercle** (r = 1,5 m, 8 s) | erreur RMS | 0,23 m | 0,11 m | **0,09 m** |

![Vent constant : le LQR garde une erreur statique, le PID et le LQI la corrigent](docs/wind.png)

**Ce qu'on en retient**

- **Le LQR est le plus rapide et le mieux amorti sur l'échelon.** Il agit sur tout l'état à la fois (position, vitesse, angle), au lieu d'empiler des boucles comme le PID.
- **Sans intégrale, le LQR ne compense pas un vent constant.** Il s'équilibre à 15,7 cm de la consigne, exactement l'écart que prédit le modèle linéaire (voir Validation). Le LQI ajoute l'intégrale de l'erreur à l'état et ramène cet écart à zéro, comme le terme I du PID.
- **Le LQR perd aussi 8 mm d'altitude sous le vent.** Le drone s'incline de 7,3°, ce qui correspond à $\arctan(c\,w / m g)$, et sa poussée verticale devient $F\cos\theta$. Le PID compense ce facteur (terme $1/\cos\theta$), alors que le LQR, linéarisé autour de $\theta = 0$, ne le voit pas. C'est une limite concrète de la linéarisation.
- **La comparaison dépend des réglages.** Les gains du PID ont été ajustés à la main, et un PID mieux réglé réduirait l'écart. L'interface permet de faire varier tous les gains et les poids Q et R pour le constater.

## Comment ça marche

### Modèle (`model.py`)

On modélise un quadrirotor dans un plan : mouvement latéral $y$, vertical $z$ et roulis $\theta$. Deux rotors à $\pm L$ du centre produisent $f_1, f_2 \in [0, f_{\max}]$, d'où une poussée $F = f_1 + f_2$ et un moment $M = (f_2 - f_1)L$ :

$$
m\ddot y = -F\sin\theta - c(\dot y - w_y), \qquad
m\ddot z = F\cos\theta - mg - c(\dot z - w_z), \qquad
I\ddot\theta = M
$$

Le vent $(w_y, w_z)$ est une vitesse d'air, et la traînée est proportionnelle à la vitesse relative. Autour du vol stationnaire ($\theta = 0$, $F = mg$), le modèle linéarisé donne $\ddot y \approx -g\theta$ : pour avancer, le drone doit d'abord s'incliner.

### PID en cascade

1. La **boucle externe** transforme l'erreur de position en accélération voulue $a_y, a_z$ (PID).
2. On en déduit la poussée $F = m(g + a_z)/\cos\theta$ et l'inclinaison voulue $\theta^* = -a_y/g$, bornée à ±30°.
3. La **boucle interne** de roulis, environ six fois plus rapide, suit $\theta^*$ (PD).

### LQR et LQI (`controllers.py`)

Le gain $K$ minimise $J = \int (x^\top Q x + u^\top R u)\,dt$ sur le modèle linéarisé. On l'obtient en résolvant l'équation de Riccati algébrique $A^\top P + PA - PBR^{-1}B^\top P + Q = 0$ (`scipy.linalg.solve_continuous_are`), puis $K = R^{-1}B^\top P$.

Le **LQI** augmente l'état avec $\int e_y$ et $\int e_z$, ce qui annule l'erreur statique sous une perturbation constante.

### Simulation (`simulation.py`)

La commande est calculée toutes les 5 ms et maintenue constante entre deux calculs (bloqueur d'ordre zéro), comme sur un vrai autopilote. Les commandes passent par le mélangeur des rotors et sont saturées. La dynamique non linéaire est intégrée par Runge-Kutta 4.

### Trois problèmes rencontrés, et leur solution

1. **L'intégrale s'emballait** (*windup*). Sur un échelon de 2 m, le LQI accumulait une erreur énorme pendant le transitoire, puis le drone se retournait. La solution est l'**intégration conditionnelle** : on n'intègre l'erreur qu'à moins de 0,5 m de la consigne.
2. **Le LQR inclinait le drone à 66°.** Calculé près du vol stationnaire, le gain réclamait une inclinaison irréaliste face à une erreur de 2 m. La solution est de **saturer l'erreur de position** à ±1 m. Le drone ne « voit » la consigne qu'à 1 m au plus, comme avec un générateur de trajectoire.
3. **Le PID réagissait lentement** à cause du même emballement de l'intégrale. La même intégration conditionnelle l'a corrigé.

## Validation

Les tests (`pytest`, exécutés à chaque push sur Python 3.11 à 3.13) s'appuient sur des solutions analytiques :

- **Linéarisation** : les matrices $A$ et $B$ coïncident avec le jacobien numérique de la dynamique non linéaire.
- **Solutions exactes** : chute libre $z = -gt^2/2$ et rotation sous moment constant $\theta = Mt^2/2I$, vérifiées à 10⁻⁹ près par l'intégrateur RK4.
- **Riccati** : le résidu de l'équation est inférieur à 10⁻⁸, et tous les pôles en boucle fermée sont stables.
- **Formule fermée** : sans traînée, l'axe vertical est un double intégrateur. Son gain LQR a une expression analytique, $K = m\left[\sqrt{q_1/r'},\ \sqrt{q_2/r' + 2\sqrt{q_1/r'}}\right]$ avec $r' = r\,m^2$, que le solveur retrouve à 10⁻⁹ près.
- **Erreur statique sous le vent** : la valeur prédite par le modèle linéaire, $x_{ss} = -(A - BK)^{-1}E\,d$, correspond à la simulation non linéaire à 2 % près. Le PID et le LQI la ramènent à moins de 5 mm.
- **Robustesse** : dans les quatre scénarios, les trois contrôleurs restent stables, sous 45° d'inclinaison et dans les limites des rotors.
- **Métriques et pas de temps** : les indicateurs sont vérifiés sur une réponse du premier ordre connue ($\tau\ln 9$, $\tau\ln 50$), et le résultat converge quand on réduit le pas de temps.
- **Interface** : l'application est exécutée sans navigateur dans chaque scénario.

## Limites

- **Modèle plan** : seulement le roulis, pas de lacet ni de tangage. Un vrai quadrirotor a 6 degrés de liberté.
- **Rotors idéaux** : la poussée change instantanément, alors qu'un moteur réel a une constante de temps de quelques dizaines de millisecondes.
- **État parfaitement connu** : pas de bruit de capteur ni d'estimateur (filtre de Kalman).
- **Aérodynamique** : traînée linéaire, sans effet de sol.
- **Comparaison dépendante des réglages** : les conclusions valent pour ces gains, qui ne sont pas optimaux pour le PID.

## Feuille de route

- [ ] Bruit de capteurs et filtre de Kalman (LQG)
- [ ] Dynamique des moteurs
- [ ] Réglage automatique du PID par optimisation, pour une comparaison plus équitable
- [ ] Modèle 3D à 6 degrés de liberté
- [x] [Démo en ligne](https://drone-control-pid-lqr-bqu2n7ak5gog33yfndbhxn.streamlit.app/) sur Streamlit Community Cloud

## Structure

```
src/drone_control/
├── model.py        # dynamique non linéaire, mélangeur, linéarisation
├── controllers.py  # PID en cascade, LQR, LQI, anti-windup
├── simulation.py   # boucle fermée RK4 + bloqueur d'ordre zéro, scénarios, métriques
└── __main__.py     # comparaison en ligne de commande et figures
streamlit_app.py    # interface interactive avec animation
tests/              # tests pytest
docs/               # figures (step, wind, gust, circle)
```

## Licence

MIT
