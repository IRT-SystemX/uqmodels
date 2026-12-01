# Abench — `data_preparation/`

**Statut :** prototype de conception V1, autonome et non intégré à la distribution Abench.

Ce document distingue le **contrat actuellement exploré** (`DataInterface`, descripteurs, perturbations, scopes et projection) du **cadrage architectural cible** (sources immuables, construction explicite des datasets, opérations sur `Dataset` et `SampleSet`). Les abstractions cibles ne sont pas toutes implémentées en V1.

## 1. Principes et unités d'information

- **Sample** : unité élémentaire d'étude, définie par l'application : ligne, fenêtre temporelle, image, objet spatial ou multimodal. Pour une série temporelle, son identité peut être portée par une table de fenêtres / instants d'intérêt, distincte du stockage des signaux.
- **Information component** : information constitutive du sample, scalaire ou structurée ; aucune hypothèse de représentation tabulaire n'est imposée.
- **Data** : composantes décrivant directement l'objet étudié.
- **Context** : composantes caractérisant les conditions d'étude, notamment pour l'évaluation contextuelle.
- **Metadata** : identité, provenance, annotations et informations auxiliaires, dont la granularité native peut être *collection*, *groupe*, *sample* ou *intra-sample*.

**Invariant :** toute métadonnée pertinente doit rester récupérable **par `sample_id`**, même si elle est stockée séparément ou définie à une autre granularité. Cela n'impose ni réduction scalaire ni duplication physique. Les opérations préservent l'identité, l'alignement et la provenance des observations.

## 2. Organisation des données et responsabilités

| Concept | Responsabilité |
|---|---|
| **`DataSource`** | Source d'origine **immuable**, spécifique à l'application (fichiers, Parquet, SQL, API, etc.). Ses modalités physiques et ses métadonnées natives sont préservées. |
| **`DataInterface`** | **Contrat abstrait d'accès et de manipulation** : charger, lire, sélectionner, caractériser, transformer et écrire. Il ne désigne pas à lui seul un jeu de données ni son emplacement. |
| **`DataStorage`** | Adaptateur de lecture/écriture et de persistance, associé à une implémentation de `DataInterface` ; les artefacts portent leurs propres références de stockage. |
| **`Dataset`** | Artefact logique construit à partir d'une ou plusieurs sources, avec schéma, informations, métadonnées, alignement et provenance ; éventuellement matérialisé. |
| **`DataLoader` + configuration** | Définissent la sélection et les modalités de chargement des samples d'un dataset. |
| **`SampleSet`** | Ensemble logique d'observations défini par le couple **`(DataLoader, configuration)`**, pour un usage d'apprentissage, validation, test ou scénario. |
| **`Batch`** | Ensemble d'observations effectivement matérialisées pour l'exécution ML/DL ; sa granularité ne coïncide pas nécessairement avec une unité d'opération. |

Les sources métiers **ne sont pas standardisées**. Une procédure applicative résout les sources, les correspondances de schémas et les accès nécessaires. Un **artefact d'alignement** peut distinguer les champs communs, les champs propres à une source et les modalités partiellement disponibles selon les sources.

### Construction explicite des datasets

La préparation est une étape reproductible, distincte du chargement expérimental :

```text
Immutable DataSource(s)
          │
          ▼
Dataset construction (application-specific preprocessing)
          │    DataInterface + DataStorage + source alignment
          ▼
        Dataset  ──> Dataset Operations ──> Enriched / Derived Dataset(s)
                                              │
                                              ▼
                                  DataLoader + configuration
                                              │
                                              ▼
                                          SampleSet
                                              │
                                              ▼
                                      SampleSet Operations
                                              │
                                              ▼
                                       Materialized batches
                                              │
                                              ▼
                                        Training / Evaluation
```

- Les `DataSource` d'origine ne sont jamais modifiées. Toute altération persistée produit un nouvel artefact ou une nouvelle version identifiable du `Dataset`.
- Le preprocessing construit explicitement les datasets, avec leur schéma, leurs correspondances de métadonnées et leur provenance.
- Le `DataLoader` **ne construit pas le dataset** : il définit, avec sa configuration, les `SampleSet` exploités par les expériences.
- Un `SampleSet` peut être une vue logique (identifiants, filtres, ordre, règles d'échantillonnage), sans copie des données. Les sélections stochastiques doivent conserver les paramètres nécessaires à leur reproduction.

## 3. Opérateurs : deux échelles d'application

Les mêmes **familles d'opérateurs** sont envisagées à deux niveaux. Leurs politiques d'exécution peuvent être partagées ; leur persistance et leur traçabilité sont distinctes.

| Opérateur | `Dataset Operations` | `SampleSet Operations` |
|---|---|---|
| **Descriptor** | Caractérise un dataset et **ajoute une métadonnée ou une feature**, sans altérer les observations sources. | Calcule une caractérisation sur les samples sélectionnés par le loader. |
| **Augmenter** | Génère/enrichit des observations pour mieux couvrir l'**Operational Design Domain (ODD)**. | Produit des observations additionnelles dans un scénario expérimental. |
| **Perturbator** | Produit des variantes contrôlées visant notamment à explorer la sensibilité et les **frontières de l'ODD**. | Applique des altérations ciblées sur les samples d'entraînement ou d'évaluation. |

- **Dataset Operations** : interviennent au niveau du dataset préparé ; résultats réutilisables et, le cas échéant, matérialisés sous forme de datasets dérivés ou d'annotations persistées.
- **SampleSet Operations** : interviennent après la sélection par le `DataLoader`, sans modifier le dataset de référence ; elles peuvent être calculées *on-the-fly*.
- La qualification *Descriptor / Augmenter / Perturbator* décrit la **finalité** de l'opération, pas son périmètre (`Global`, `Grouped`, `Sample`) ni son emplacement d'exécution.
- Un `Descriptor` peut produire une métadonnée à granularité native ou une **feature** dans l'espace `data` / `context`, selon sa signification ; il n'est pas limité à une projection dans `context`.

### Politiques génériques d'exécution et de restitution

| Dimension | Politique | Sémantique |
|---|---|---|
| **Execution scope** | `Global` / `GlobalScope` | Une exécution sur l'ensemble considéré. |
| | `Grouped` / `GroupedScope` | Une exécution par groupe défini via les données, le contexte ou des métadonnées scalaires ; une *slice* peut sélectionner des groupes présentant une structure particulière. |
| | `Sample` / `SampleScope` | Une exécution par sample, indépendamment de sa structure interne. |
| **Result projection** | `Collect` | Conserve les résultats avec leur granularité native et l'identité des unités d'exécution (équivalent conceptuel de `aggregate_results()`). |
| | `Broadcast` | Rend un résultat accessible aux samples associés à son unité d'exécution, sans exiger de duplication physique. |
| | `Merge` | Réconcilie les résultats avec les données par clés explicites, en contrôlant identité, cardinalité et éventuels conflits. |

`Execution scope` et `Result projection` sont **orthogonaux** : un calcul groupé peut être conservé à la granularité du groupe (`Collect`) ou projeté sur ses samples (`Broadcast`). `Merge` est une opération de réconciliation, éventuellement composable avec les deux autres, et non nécessairement une alternative exclusive.

**Limites V1 :** `GlobalScope`, `GroupedScope`, `SampleScope`, `aggregate_results()`, `broadcast_results()` et la fusion par identifiant pour les perturbations sont les mécanismes du prototype. La politique `Merge` généralisée, notamment pour les changements de cardinalité, relève du cadrage cible.

## 4. Guidelines : coûts, persistance et traçabilité

Le niveau d'application d'une altération est un **choix de conception**, déterminé par son coût, sa réutilisation et ses besoins d'auditabilité.

| Critère | Dataset Operations | SampleSet Operations |
|---|---|---|
| **Moment** | Préparation / enrichissement du dataset | Chargement / scénario expérimental |
| **Matérialisation** | Généralement persistée ou réutilisable | Généralement calculée *on-the-fly* |
| **Coût de stockage** | Potentiellement élevé | Généralement limité |
| **Coût de calcul** | Principalement en amont | Potentiellement répété à chaque expérience / époque |
| **Traçabilité** | Provenance, source, version et artefact dérivé | Configuration, sélection, version d'opérateur, graine et contexte d'exécution |
| **Réutilisation** | Plusieurs modèles et expériences | Scénarios ou expériences ciblés |

**Guideline :** privilégier les opérations `Dataset` pour les transformations coûteuses, réutilisables ou nécessitant une traçabilité persistante ; privilégier les opérations `SampleSet` pour les altérations légères, stochastiques ou propres à un scénario. Ce n'est **pas une règle absolue** : la persistance peut être choisie indépendamment du niveau d'application.

**Reproductibilité :** le calcul *on-the-fly* n'exonère pas de tracer l'identité des samples, la configuration, les versions de code, les états aléatoires pertinents et, si nécessaire, l'ordre / l'époque d'exécution. Les opérations modifiant la cardinalité doivent définir l'identité et la filiation des nouveaux samples.

## 5. Prototype V1 : fichiers et contrat API

Le tableau décrit **les modules du template actuel**, et non un inventaire des nouveaux composants à implémenter.

| Fichier | Responsabilité actuelle |
|---|---|
| `data_interface.py` | Contrat `DataInterface`, espaces informationnels et `MetadataField`. |
| `descriptor.py` | Contrat `Descriptor` et orchestration du calcul. |
| `perturbator.py` | Contrat `Perturbator` et fusion de transformations. |
| `strategies.py` | Scopes global / groupé / sample et agrégation / broadcast. |
| `pandas_interface.py` | Backend de référence `PandasDataInterface`. |
| `example.py` | Exemple indépendant du domaine (DataFrame, groupes et métadonnées fines). |
| `tests/` | Tests des contrats et invariants. |

Les abstractions `DataSource`, `DataStorage`, `Dataset`, `SampleSet`, `Augmenter` et les opérations de `SampleSet` constituent ici un **cadrage architectural** ; leur présence dans ce README ne signifie pas qu'elles sont déjà implémentées.

### Accès aux informations

- `sample_ids` : identifiants stables des unités d'étude.
- `get_component(name, sample_ids=..., role="data"|"context")` : valeurs **ordonnées** selon les `sample_ids` demandés, quel que soit leur type natif.
- `get_components(names, ...)` / `get_context(names, ...)` : accès à plusieurs composantes.
- `add_components({name: {sample_id: value}}, role=..., overwrite=False)` : ajout / mise à jour explicite ; aucun écrasement par défaut.

### Accès aux métadonnées

- `get_metadata(names, sample_ids=..., resolution="sample")` : `{nom: {sample_id: valeur_native}}` ; les tableaux intra-sample restent structurés.
- `get_metadata(..., resolution="native")` : objets `MetadataField` conservant `granularity` et `alignment`.
- `add_metadata({nom: valeurs}, granularity=..., alignment=..., overwrite=False)` : ajout / mise à jour sans exposer le backend.
- `granularity="group"` : `alignment="metadata.group_id"` (ou `data.xxx`, `context.xxx`) précise la résolution d'un sample vers son groupe.
- `granularity="intra_sample"` : séquence, carte ou objet structuré accessible par sample ; `alignment="time_step"` documente un axe interne, dont l'alignement fin reste applicatif.

### Sélection et transformations

- `select_samples(ids)` : sélection préservant données, contexte et résolutions de métadonnées accessibles.
- `group_samples(field, role=...)` : sous-collections selon un identifiant **scalaire** accessible par sample.
- `replace_samples(updated)` : réconciliation par identité, sans changement implicite du schéma ou du nombre de samples ; utilisée pour les perturbations groupées.

`PandasDataInterface.from_dataframe()` associe actuellement le contrat à une représentation en mémoire et permet d'ajouter des métadonnées externes (*sidecar*). **À terme**, la séparation `DataInterface` / `DataStorage` devra éviter de confondre le contrat abstrait, les données et leur emplacement physique. D'autres backends pourront exposer tableaux, séquences, graphes ou références vers des objets externes.

## 6. Exemple V1 : descripteur et perturbation groupés

```python
from datapréparation.example import MeanDescriptor, CenterPerturbator, make_example_data
from datapréparation import (
    GroupedScope, evaluate_descriptor, broadcast_results, apply_perturbator
)

source = make_example_data()
groups = GroupedScope("group_id", role="metadata")

# Compute one mean per group and attach it as context to each sample.
result = evaluate_descriptor(source, MeanDescriptor("value"), groups, name="group_mean")
enriched = broadcast_results(source, result, target="context")

# Center each group independently while preserving sample identity.
perturbed = apply_perturbator(enriched, CenterPerturbator("value"), groups)

# Retrieve structured time-step metadata without reducing its granularity.
quality = perturbed.get_metadata(["step_quality"], sample_ids=["s1"])
assert quality["step_quality"]["s1"] == [1, 1, 0]
```

Ici, `source` est un objet **`PandasDataInterface` de démonstration**, et non le `DataSource` immuable du cadrage cible. Pour un sample constitué d'une fenêtre temporelle, les données peuvent contenir un vecteur/tenseur et `step_quality` des annotations par pas, avec un alignement défini par l'application.

## 7. Frontières et décisions ouvertes

1. **Construction des samples :** le passage des sources brutes aux unités d'étude demeure applicatif ; pour les séries temporelles, un catalogue de fenêtres peut référencer des signaux stockés séparément.
2. **Alignement multi-sources :** formaliser un artefact commun préservant les champs spécifiques à chaque source et les modalités absentes dans certaines sources.
3. **Métadonnées fines :** pas encore de langage général de jointure intra-sample ; l'intégrité des axes temporels relève des backends spécialisés.
4. **Transformations structurelles :** modifications d'identité/cardinalité, divisions/fusions et chevauchements refusés en V1 ; prévoir ultérieurement des politiques explicites de filiation et de réconciliation pour les augmentations.
5. **Broadcast avec recouvrement :** refusé en V1 ; nécessitera une règle de réduction ou de résolution des conflits.
6. **Intégration Abench :** factory `ABDataExperiment`, objets de stockage et persistance des métadonnées en dehors du périmètre V1. Le triplet `(data, context, metadata)` doit rester récupérable pour chaque sample.
7. **Opérations `SampleSet` :** à définir lors de l'évolution des `DataLoader` ; ne pas confondre une unité d'exécution (`Grouped`, `Sample`, etc.) et un batch matériel.
8. **Rétrocompatibilité :** conserver les fonctions Pandas existantes (`enrich_add_descriptors`, `apply_perturbations`) ; des adaptateurs pourront les envelopper sans rendre Pandas obligatoire dans le contrat abstrait.

## 8. Exécution du prototype

Depuis le répertoire parent :

```bash
python -m data_preparation.example
python -m pytest -q data_preparation/tests
```

Prérequis : `pandas`, `numpy` et `pytest` (tests uniquement). L'API abstraite n'importe ni Pandas ni NumPy.
