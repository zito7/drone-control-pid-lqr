# Drone : PID contre LQR

[![CI](https://github.com/zito7/drone-control-pid-lqr/actions/workflows/ci.yml/badge.svg)](https://github.com/zito7/drone-control-pid-lqr/actions/workflows/ci.yml)
[![Démo Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://zito7.github.io/drone-control-pid-lqr/)

**▶ Démo : [zito7.github.io/drone-control-pid-lqr](https://zito7.github.io/drone-control-pid-lqr/)**, qui tourne entièrement dans ton navigateur (Python en WebAssembly via [stlite](https://github.com/whitphx/stlite)). Pas de serveur, donc rien qui s'endort.

En cours de commande, on apprend le PID et le LQR sur papier, mais on les voit rarement se battre contre le même coup de vent. J'ai donc construit un drone simulé et je lui ai donné trois pilotes : un PID en cascade, un LQR et un LQR avec action intégrale (LQI). Les trois volent côte à côte dans la démo, et on peut changer leurs réglages en direct.

Le drone n'est pas idéal : sa dynamique est non linéaire, ses rotors ont une poussée maximale, le vent souffle par rafales et la commande n'est recalculée que 200 fois par seconde, comme sur un vrai autopilote.

Il fait partie d'une petite famille de simulateurs : le [jumeau numérique de fusée](https://github.com/zito7/rocket-digital-twin) pour monter, l'[outil de mécanique orbitale](https://github.com/zito7/orbital-mechanics-tool) pour tourner autour de la Terre, et les [drones de secours pour Haïti](https://github.com/zito7/haiti-drone-relief), où les drones servent enfin à quelque chose de concret.

[Essayer la démo](https://zito7.github.io/drone-control-pid-lqr/) : réglez les gains, lancez une rafale et regardez qui panique en premier. (Spoiler : c'est souvent le PID.)

*English: a planar quadrotor simulator comparing cascaded PID, LQR and LQI under wind gusts, with nonlinear dynamics, rotor saturation and a 200 Hz controller, checked against analytic solutions.*

[![L'application](docs/app.png)](https://zito7.github.io/drone-control-pid-lqr/)

## L'essayer chez soi

```bash
git clone https://github.com/zito7/drone-control-pid-lqr
cd drone-control-pid-lqr
pip install -e ".[dev]"

streamlit run streamlit_app.py
python -m drone_control --plot docs    # compare les trois pilotes sur chaque scénario
pytest
```

## Ce que ça donne

J'ai testé les trois pilotes sur quatre situations, avec un drone de 1 kg capable de soulever deux fois son poids.

| Situation | Ce qu'on mesure | PID | LQR | LQI |
|---|---|---|---|---|
| Déplacement de 2 m sur le côté et 1 m vers le haut | dépassement, temps pour se stabiliser | 3,5 %, 5,6 s | 0 %, 1,7 s | 2,3 %, 2,0 s |
| Vent constant de 5 m/s | écart final à la consigne | 0 | 15,7 cm | 0 |
| Rafale de 8 m/s pendant 2 s | écart maximal | 33 cm | 21 cm | 17 cm |
| Suivi d'un cercle de 1,5 m | erreur moyenne | 23 cm | 11 cm | 9 cm |

![Sous un vent constant, le LQR garde un écart, le PID et le LQI le rattrapent](docs/wind.png)

Le LQR gagne nettement sur le déplacement : il agit sur la position, la vitesse et l'inclinaison en même temps, au lieu d'empiler des boucles comme le PID. Par contre, sous un vent constant, il reste bloqué à 15,7 cm de sa cible et n'y revient jamais. Il lui manque une action intégrale. Le LQI la lui ajoute, et l'écart disparaît, comme avec le terme I du PID.

Un détail que je n'avais pas prévu : sous le vent, le LQR perd aussi 8 mm d'altitude. Le drone s'incline de 7,3° pour résister au vent, ce qui correspond exactement à $\arctan(c\,w / m g)$. Sa poussée verticale ne vaut plus que $F\cos\theta$. Le PID corrige ce facteur, alors que le LQR, calculé pour un drone à plat, ne le voit pas. C'est une limite très concrète de la linéarisation.

Une précision honnête : j'ai réglé les gains du PID à la main. Avec un meilleur réglage, l'écart avec le LQR se réduirait. Ce tableau compare mes réglages, pas les méthodes dans l'absolu. La démo permet justement de jouer avec les gains et les poids pour le constater.

## Le modèle

Le drone se déplace dans un plan : de côté ($y$), en hauteur ($z$) et en roulis ($\theta$). Ses deux rotors, placés à une distance $L$ du centre, produisent des poussées $f_1$ et $f_2$, d'où une poussée totale $F = f_1 + f_2$ et un moment $M = (f_2 - f_1)L$ :

$$
m\ddot y = -F\sin\theta - c(\dot y - w_y), \qquad
m\ddot z = F\cos\theta - mg - c(\dot z - w_z), \qquad
I\ddot\theta = M
$$

Le vent $(w_y, w_z)$ est une vitesse d'air, et la traînée dépend de la vitesse du drone par rapport à cet air. Près du vol stationnaire, $\ddot y \approx -g\theta$ : pour avancer, le drone doit d'abord s'incliner. Tout le comportement du PID en cascade découle de là.

## Les trois pilotes

Le **PID en cascade** a deux étages. Le premier transforme l'erreur de position en accélération voulue. On en tire la poussée, $F = m(g + a_z)/\cos\theta$, et l'inclinaison à prendre, $\theta^* = -a_y/g$, limitée à 30°. Le second étage, environ six fois plus rapide, ajuste l'inclinaison.

Le **LQR** cherche la commande qui minimise $J = \int (x^\top Q x + u^\top R u)\,dt$ pour le modèle linéarisé. On obtient son gain en résolvant l'équation de Riccati, ce que fait `scipy.linalg.solve_continuous_are`. Les poids $Q$ et $R$ disent ce qui compte le plus : rester sur la cible, ou économiser les moteurs.

Le **LQI**, c'est le même LQR, auquel on ajoute l'intégrale des erreurs de position.

## Ce qui n'a pas marché du premier coup

La première fois que j'ai lancé le LQI sur un déplacement de 2 m, le drone s'est retourné. Pendant toute la manœuvre, l'intégrale accumulait une erreur énorme, puis elle se « vidait » d'un coup. C'est l'emballement de l'intégrale, ou *windup*. Je n'intègre maintenant l'erreur que quand le drone est à moins de 50 cm de sa cible.

Le LQR, lui, inclinait le drone à 66° sur ce même déplacement. Son gain est calculé pour de petits écarts autour du vol stationnaire, pas pour une erreur de 2 m. J'ai limité l'erreur de position qu'il voit à 1 m : le drone ne « regarde » jamais la cible à plus d'un mètre, comme s'il suivait une trajectoire générée progressivement.

Enfin, le PID était lent pour la même raison que le LQI. La même correction l'a réglé.

## Comment je sais que c'est juste

Je compare le simulateur à des cas dont je connais la réponse exacte :

- mes matrices de linéarisation correspondent au calcul numérique des dérivées de la dynamique complète ;
- la chute libre donne $z = -gt^2/2$ et la rotation sous moment constant $\theta = Mt^2/2I$, à 10⁻⁹ près ;
- sans traînée, l'axe vertical est un double intégrateur, dont le gain LQR a une formule fermée, et le solveur la retrouve ;
- l'écart du LQR sous le vent correspond, à 2 % près, à ce que prédit le modèle linéaire, $x_{ss} = -(A - BK)^{-1}E\,d$ ;
- dans les quatre situations, les trois pilotes restent stables, sous 45° d'inclinaison et dans les limites des rotors.

Les tests tournent à chaque push sur Python 3.11, 3.12 et 3.13.

## Limites

Le modèle reste en 2D : un vrai quadrirotor a six degrés de liberté. Les moteurs réagissent instantanément, alors que les vrais mettent quelques dizaines de millisecondes. Le drone connaît son état parfaitement, sans bruit de capteur. La traînée est linéaire et il n'y a pas d'effet de sol.

La prochaine étape serait d'ajouter du bruit sur les capteurs et un filtre de Kalman, puis de régler le PID par optimisation pour rendre la comparaison plus équitable.

## Organisation du code

```
src/drone_control/
  model.py        # dynamique, mélange des rotors, linéarisation
  controllers.py  # PID en cascade, LQR, LQI
  simulation.py   # boucle fermée, scénarios, mesures
  __main__.py     # comparaison en ligne de commande
streamlit_app.py
tests/
```

Licence MIT.
