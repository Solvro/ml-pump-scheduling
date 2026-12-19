# GNN + RL do sterowania pompami: przegląd literatury

Przegląd z grudnia 2026. Szukaliśmy prac, które łączą grafowe sieci neuronowe (GNN) z uczeniem ze
wzmocnieniem (RL) do sterowania pompami w sieciach wodociągowych, oraz pomysłów z pokrewnych
dziedzin. Opisy prac pochodzą głównie z abstraktów; pełnych tekstów nie czytaliśmy.
Na końcu są decyzje, które z tego wynikają dla [polityki GNN w repo](../models/gnn_ppo.md).

## 1. RL do sterowania pompami bez grafów

- **Hajgató, Paál, Gyires-Tóth (2020)**, *Deep Reinforcement Learning for Real-Time Optimization of
  Pumps in Water Distribution Systems*, JWRPM ([arXiv 2010.06460](https://arxiv.org/abs/2010.06460),
  kod [BME-SmartLab/rl-wds](https://github.com/BME-SmartLab/rl-wds)).
  - Dueling DQN z siecią w pełni połączoną (MLP). Obserwacja to ciśnienia w węzłach, akcja to
    zwiększenie lub zmniejszenie prędkości pomp o stały krok.
  - Sieci Anytown-mod i D-Town-mod. Agent osiąga sprawność powyżej 0,98 względem najlepszego
    optymalizatora (Nelder-Mead, ewolucja różnicowa) i działa w czasie rzeczywistym.
  - Optymalizuje pojedynczy stan, bez taryfy i bez zbiorników jako magazynu energii na dobę.
- **Pei i in.**, *Real-Time Pump Scheduling in Water Distribution Networks Using Deep Reinforcement
  Learning*, JWRPM ([DOI](https://doi.org/10.1061/JWRMD5.WRENG-6476),
  kod [RTC_WDNs](https://github.com/githubwateruse/RTC_WDNs/)).
  - PPO trenowane offline. Według abstraktu daje niższy koszt eksploatacji niż optymalizacja odporna.
  - Ich zmodyfikowany Anytown może się przydać jako sieć testowa.
- **Hu, Gao, Zhong, Wu, Liu (2023)**, *Real-Time Scheduling of Pumps in Water Distribution Systems
  Based on Exploration-Enhanced Deep Reinforcement Learning*, Systems 11(2)
  ([link](https://www.mdpi.com/2079-8954/11/2/56)).
  - E-PPO: PPO z premią za entropię w celu polityki i z osobnymi parametrami polityki i funkcji wartości.
  - Znormalizowany stan. Uczy się prawie optymalnych harmonogramów dla różnych rozkładów popytu.
  - Decyzja zajmuje 0,42 s.
- **Donâncio, Vercouter, Roclawski (2022)**, *The Pump Scheduling Problem: A Real-World Scenario for
  Reinforcement Learning* ([arXiv 2210.11111](https://arxiv.org/abs/2210.11111)).
  - Symulator i 3 lata danych minutowych z prawdziwej pompowni: 4 pompy o stałej prędkości,
    2 zbiorniki wieżowe.
  - Epizodyczny POMDP z dobą jako epizodem, tak samo jak u nas. Ograniczenia: liczba przełączeń
    i wymiana wody w zbiornikach.

Wniosek: RL do pomp działa na pojedynczych sieciach, ale wszystkie te prace używają MLP albo
konwolucji na wektorze. Polityka jest związana z jedną siecią i nie przenosi się na inną.

## 2. GNN w sieciach wodociągowych: predykcja stanu

- **Hajgató, Gyires-Tóth, Paál (2021)**, *Reconstructing nodal pressures in water distribution systems
  with graph neural networks* ([arXiv 2104.13619](https://arxiv.org/abs/2104.13619)): ChebNet odtwarza
  ciśnienia w całej sieci z kilku czujników.
- **Truong, Tello, Lazovik, Degeler (2024)**, *Graph Neural Networks for Pressure Estimation in Water
  Distribution Systems*, Water Resources Research ([arXiv 2311.10579](https://arxiv.org/abs/2311.10579),
  kod [DiTEC-project/gnn-pressure-estimation](https://github.com/DiTEC-project/gnn-pressure-estimation)).
  - GATRes: atencja grafowa z połączeniami resztowymi. Błąd mniejszy średnio o ok. 40% niż
    we wcześniejszych pracach.
  - Pretrening na wielu sieciach pozwala użyć modelu na sieciach niewidzianych w treningu.
- **Ashraf i in. (2022)**, *Spatial Graph Convolution Neural Networks for Water Distribution Systems*
  ([arXiv 2211.09587](https://arxiv.org/abs/2211.09587)): GCN z cechami węzłów i krawędzi.
  Cechy krawędzi są aktualizowane w każdej warstwie.

Wniosek: GNN dobrze modelują hydraulikę i przenoszą się między sieciami. Ważne są cechy krawędzi
(rury, pompy) i połączenia resztowe.

## 3. GNN + RL w wodociągach

- **PI-HydroGNN** (Scientific Reports, 2026, [link](https://www.nature.com/articles/s41598-026-57290-y)):
  grafowa sieć czasoprzestrzenna (GCN + TCN) z modułem DQN do sterowania pompami, ograniczenia
  jako CMDP. Testy na sieciach EPANET. Jednocześnie wykrywa wycieki i estymuje stan sieci.
- **MARL dla pompowni** (Computers & Operations Research, 2025,
  [link](https://sciencedirect.com/science/article/abs/pii/S0305054825002503)): wieloagentowe RL,
  w którym GNN na grafie stanu koordynuje pompy jednej pompowni, a nie całej sieci.
- **TwinAI-Demo** (IFIP Networking 2026, [PDF](https://dl.ifip.org/db/conf/networking/networking2026/1571268471.pdf)):
  agent grafowego RL steruje zaworami w cyfrowym bliźniaku, żeby zmniejszyć straty wody.
  Stan rur decyduje, jak informacja płynie między sąsiednimi węzłami.

Wniosek: kierunek jest młody. Nie ma ustalonej architektury GNN + RL do harmonogramu pomp,
wspólnego benchmarku ani wyników zero-shot na nowych sieciach. To jest luka, którą bada ten projekt.

## 4. Pomysły z innych dziedzin

- **NerveNet** (Wang i in., ICLR 2018, [strona](https://www.cs.toronto.edu/~tingwuwang/nervenet.html)):
  - polityka GNN na grafie ciała robota, jedna głowica akcji ze wspólnymi wagami dla każdego stawu;
  - trenowana PPO;
  - przenosi się zero-shot na większe roboty, a MLP nie;
  - wspólne wagi polityki i funkcji wartości pogarszały PPO.
- **Snowflake** (Blake i in., NeurIPS 2021, [arXiv 2103.01009](https://arxiv.org/abs/2103.01009)):
  przy dużych grafach aktualizacje polityki GNN stają się niestabilne. Pomaga zamrożenie części wag.
- **CoLight** (Wei i in., CIKM 2019, [arXiv 1905.05717](https://arxiv.org/abs/1905.05717)): atencja
  grafowa między skrzyżowaniami w sterowaniu sygnalizacją, parametry wspólne dla wszystkich skrzyżowań.
- **Sieci energetyczne**:
  - przegląd graph RL ([arXiv 2407.04522](https://arxiv.org/abs/2407.04522)): MLP źle znosi zmiany
    topologii, GNN lepiej;
  - GCN + DRL do sterowania napięciem (PNNL) jest lepsze od MLP przy zmianach topologii;
  - praca o magazynach energii ([arXiv 2603.26264](https://arxiv.org/abs/2603.26264)): przeniesienie
    zero-shot między systemami pogarsza wyniki.
- **Ostrzeżenie z pracy o ewakuacji przybrzeżnej** (NeurIPS 2026,
  [link](https://neurips.cc/virtual/2026/174521)): PPO na grafie nie pobiło dostrojonych reguł,
  a wyłączenie message passing prawie nie zmieniło wyniku. Wartość GNN trzeba więc pokazać ablacją
  względem MLP, a nie zakładać.

Ogólne prace, z których korzysta architektura:
- Graph Network (Battaglia i in., 2018, [arXiv 1806.01261](https://arxiv.org/abs/1806.01261)):
  blok z aktualizacją krawędzi, węzłów i wektora globalnego;
- over-squashing (Alon i Yahav, ICLR 2021, [arXiv 2006.05205](https://arxiv.org/abs/2006.05205)):
  informacja z odległych węzłów słabo przechodzi przez wiele warstw message passing;
- PPO (Schulman i in., 2017, [arXiv 1707.06347](https://arxiv.org/abs/1707.06347)) i szczegóły
  implementacji w stylu CleanRL (Huang i in., ICLR Blog Track 2022,
  [link](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/)).

## 5. Ograniczenia w RL i strojenie PPO

Przegląd do strojenia modelu na jednej sieci (grudzień 2026).

**Ograniczenia: kara czy Lagrange.**
- Prace o RL do pomp przeważnie wliczają ograniczenia jako kary w nagrodzie. W jednej z nich
  ([Complex & Intelligent Systems, 2026](https://link.springer.com/article/10.1007/s40747-026-02244-0))
  usunięcie kary za bezpieczeństwo podniosło odsetek naruszeń z 15% do 68%. Kara działa, ale jej
  waga ustala kompromis między kosztem a bezpieczeństwem i trzeba ją dobrać ręcznie.
- Ograniczenia można też zapisać jako CMDP: minimalizujemy koszt przy średniej liczbie naruszeń
  nie większej niż budżet. PPO-Lagrangian (Ray, Achiam, Amodei 2019,
  [Safety Gym](https://cdn.openai.com/safexp-short.pdf)) dodaje do nagrody λ × koszt naruszeń
  i podnosi λ, dopóki naruszeń jest więcej niż budżet.
- **PID Lagrangian** (Stooke, Achiam, Abbeel, ICML 2020,
  [arXiv 2007.03964](https://arxiv.org/abs/2007.03964),
  [PMLR](https://proceedings.mlr.press/v119/stooke20a.html)). Zwykła aktualizacja λ to regulator
  całkujący: λ oscyluje, a polityka na przemian łamie ograniczenia i przesadnie ich unika.
  Człon proporcjonalny i różniczkowy tłumią te oscylacje. Autorzy pokazują też, że metoda nie
  zależy od skali nagrody i kosztu.

**Strojenie PPO.** Andrychowicz i in. (ICLR 2021, *What Matters in On-Policy Reinforcement Learning?*,
[arXiv 2006.05990](https://arxiv.org/abs/2006.05990)) przetestowali ok. 250 tys. konfiguracji PPO.
Zalecają osobne sieci aktora i krytyka, `lr` ok. 3e-4, GAE λ ok. 0,9 i obcięcie ok. 0,25.
Najwięcej zależy od normalizacji obserwacji i inicjalizacji ostatniej warstwy polityki
(rozkład bliski jednostajnego). Nasza pętla ma te elementy od początku.

**Agregacja w GNN.** PNA (Corso i in., NeurIPS 2020, [arXiv 2004.05718](https://arxiv.org/abs/2004.05718))
łączy kilka agregatorów (średnia, maksimum, minimum, odchylenie). Sama średnia nie odróżnia
niektórych sąsiedztw. U nas jest to opcja `aggregation: mean_max`.

**Randomizacja domeny.** Polityka trenowana na zróżnicowanych warunkach lepiej znosi warunki
testowe (Tobin i in. 2017, [arXiv 1703.06907](https://arxiv.org/abs/1703.06907)). Dlatego doby
treningowe losujemy z tych samych typów co doby testowe benchmarku, z innymi seedami.

## 6. Decyzje dla naszego modelu

| decyzja | skąd |
|---------|------|
| jedna głowica akcji ze wspólnymi wagami dla każdej pompy | NerveNet, CoLight: model działa przy dowolnej liczbie pomp |
| osobne enkodery aktora i krytyka | NerveNet: wspólne wagi szkodzą PPO; E-PPO też rozdziela parametry |
| bloki Graph Network z wektorem globalnym w każdej warstwie | na Net3 od pomp do zbiorników jest 6–25 krawędzi (średnica grafu 30); kilka warstw lokalnego message passing nie widzi zbiorników, a wiele warstw cierpi na over-squashing |
| cechy krawędzi aktualizowane w każdej warstwie, krawędzie w obu kierunkach | Ashraf i in.; przepływ i stan pompy są cechami krawędzi |
| połączenia resztowe i LayerNorm | GATRes; stabilność głębszych GNN |
| PPO z premią za entropię we własnej pętli | NerveNet, Pei i in., E-PPO; SB3 nie obsługuje grafów o różnych rozmiarach (#4) |
| ablacja MLP vs GNN na tej samej sieci | praca o ewakuacji: zysk z GNN trzeba zmierzyć (#1) |
| test zero-shot na odłożonych sieciach | sieci energetyczne: przeniesienie między systemami bywa słabe (#4, #7) |
| cel uczenia: koszt energii + λ × liczba naruszeń, λ z regulatora PID | kara działa, ale jej waga to ręczny kompromis; PID Lagrangian stabilizuje λ (Stooke i in.); u nas stała kara oscylowała ([strojenie](../models/gnn_ppo.md#strojenie)) |
| doby treningowe ze wszystkich typów dób benchmarku, losowe poziomy startowe | randomizacja domeny; polityka musi znać cel poziomu końcowego i awarie z obserwacji |
