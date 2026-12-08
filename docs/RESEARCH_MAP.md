# Mapa de investigación y migración

Actualizado el 7 de diciembre de 2026. Este documento evita duplicar manuscritos, motores y resultados entre repositorios.

## Consolidación de investigación — 7 de diciembre de 2026

Las versiones estables se conservan. Las siguientes instantáneas de investigación incluyen fuentes, evidencia y límites; no son nuevas versiones estables, arbitraje humano ni reivindicaciones de prioridad.

| Línea | Entrega versionada |
|---|---|
| **IAMath RC7.9 Recursive Certificate Preview** | [Candidata completa, documentación y pruebas](https://github.com/sgarcia87/iam-certified-reasoning/tree/137738639339637e1ebf9b5a2646551d79cfc8b1/candidates/rc7.9-recursive-preview-2026-12-07). 1.323 archivos, 1.322 hashes; [integridad en CI](https://github.com/sgarcia87/iam-certified-reasoning/actions/runs/47931941995). Incluye adaptación con sesgo compartido, migración y aislamiento de M01 histórico, verificación detallada, búsqueda por presupuesto y recuperación optativa de planes factibles, así como certificados recursivos GMP con dependencias compartidas. Construcción certificada de un primo de 16.384 bits, no búsqueda general del siguiente primo a ese tamaño. Candidata experimental; v0.2.5 estable sin cambios. |
| Observa Lab — nuevas investigaciones | [Cuatro pilotos y archivos originales](https://github.com/sgarcia87/observa-lab/tree/1b7246334ad7add175d2a2e6bc9ba09ad24ec7de/research/2026-12-07) (repositorio privado): caolinita, geometría instrumental, trazabilidad de calibraciones y selección de adquisiciones. Motor v0.1.0 sin cambios; investigación separada del producto desplegado. Sin validación industrial ni ahorro de adquisiciones demostrado. |
| IAMath RC6 Continuous Preview (histórica) | [Candidata completa, código y auditorías](https://github.com/sgarcia87/iam-certified-reasoning/tree/d0f3647a4fa50a2a499af404fba8f75fefc97f9f/candidates/rc6-continuous-preview-2026-12-07); [ZIP exacto](https://github.com/sgarcia87/iam-certified-reasoning/blob/d0f3647a4fa50a2a499af404fba8f75fefc97f9f/candidates/rc6-continuous-preview-2026-12-07/IA_m_v0.3.0-rc6-continuous-preview.zip). RC5: momentos exactos, bandas, incompatibilidad y selector conjunto de fase/momentos. RC6: hasta dos lecturas adaptativas continuas y planes fijos con errores politópicos, certificados de coste mínimo. 789 archivos, 788 hashes; [ensamblaje e integridad en CI](https://github.com/sgarcia87/iam-certified-reasoning/actions/runs/47862914029). Regresión histórica completa en RC5, parcial en RC6 por agotamiento de tiempo; versión estable v0.2.5 intacta. |
| IAMath rc3 y rc4 experimental | [Candidatas completas y fuentes de revisión](https://github.com/sgarcia87/iam-certified-reasoning/tree/71b2764c254e0b2bc71e427ae7197c092391999c/candidates/rc4-experimental-2026-12-07): rc3 congelada, M01 estricto y supervisado, M09 racional exacto y respaldo acotado. [Integridad en CI](https://github.com/sgarcia87/iam-certified-reasoning/actions/runs/47836853557): 425 y 486 hashes de manifiesto, los 426 archivos de rc3 intactos en rc4. |
| M8 y observabilidad formal | [Híbrido elíptico/Pocklington en Lean](https://github.com/sgarcia87/iam-certified-reasoning/tree/7c0498f59351b0f144e500e03324b289ecf5eab2/formal/m8), [ejecución satisfactoria de 601 cifras](https://github.com/sgarcia87/iam-certified-reasoning/actions/runs/47725394414) y [mínimo de cinco o seis consultas](https://github.com/sgarcia87/iam-certified-reasoning/tree/107757afef7f51e2b1e03cee29f39bb1d07cf027/formal/lean). Son las garantías del modelo y del comprobador Lean correspondientes, no una formalización de todo IAMath. |
| Homometría matemática | [Fases invisibles, ruido y selector óptimo](https://github.com/sgarcia87/modular-homometry/tree/9e0be43b238265231cb4e505010ae8642be60317/research/phase-probes-2026-12-07): separación fija y adaptativa de hipótesis con costes y error angular acotado. Deriva en bosque, alfabeto finito para la adaptación; no sensibilidad instrumental demostrada. |
| Homometría cosmológica | [Tres y seis modos y controles de fase](https://github.com/sgarcia87/cosmological-homometry/tree/14d38e8e106eb17b6cd52bcd25aed5b748ac8d46/research/phase-observability-2026-12-07): modelos FLRW prescritos; mejora de contraste al añadir modos, pero señal extremadamente pequeña en el catálogo grande. No nueva teoría gravitatoria. |
| Observa Lab | [Piloto Georgia, anatasa y estabilidad](https://github.com/sgarcia87/observa-lab/tree/1d2e49b376c7851bfac162b8862efaa6dac6a8f4/research/georgia-2026-12-07) (repositorio privado): cambia el modelo preferido entre regiones de ajuste y validación. No identificación estructural ni homometría exacta demostrada; datos originales de Li3YCl6 pendientes. |

**Precaución de uso (antecedente RC3–RC6):** el verificador M01 antiguo de rc3 admite un contraejemplo con testigos flotantes. La candidata rc4 introduce comprobación entera estricta para M01 lineal y M09 exacto con trazabilidad de la transformación; no debe interpretarse como una corrección de todos los módulos heredados ni un entorno de seguridad completo. Las pruebas internas de rc4 incluyen 144 ejecuciones históricas M01, 319 certificaciones M09, 96 peticiones nuevas mixtas y 1.245 mutaciones rechazadas. La mejora de latencia procede de reutilizar procesos; M8 sigue siendo más lento que PARI con testigos equivalentes. Evaluación externa, revisión formal de las nuevas protecciones y calibración experimental siguen pendientes. No se ha actualizado Zenodo.

**Uso actual:** para las operaciones M01 `linear` y `linear_batch`, RC7.9 conserva las rutas protegidas y la migración explícita de registros antiguos; la reproducción histórica no debe presentarse como certificación protegida. RC7.9 mantiene sus limitaciones declaradas, entre ellas la falta de una nueva regresión integral y auditoría ciega externa. El control de integridad no sustituye una comprobación matemática. Los resultados de Observa Lab corresponden a pilotos, no a validación industrial. No se han modificado Zenodo ni las versiones archivadas.

**Alcance histórico de RC6 (no describe RC7.9):** 9.786 contrastes exactos del prototipo y 80 modelos de referencia adicionales (30 fronteras); ejemplos sintéticos con costes fijo/adaptativo 3/2 y 5/3. Las rutas de adaptación continua (hasta dos lecturas, errores separados) y de planes fijos con errores compartidos/politópicos aún no están unificadas. La auditoría RC6 conserva la regresión histórica RC5 y reproduce una parte directamente; no acredita nueva regresión completa, validación instrumental, formalización integral ni evaluación ciega externa. Zenodo permanece sin cambios.

## Reparto de responsabilidades

| Repositorio | Responsabilidad y estado |
|---|---|
| IA_m | Proyecto central. Arquitectura, dirección, referencias, evaluación y trazabilidad. |
| [iam-certified-reasoning](https://github.com/sgarcia87/iam-certified-reasoning) | Código y benchmarks de razonamiento verificable. [Integración estable M1–M12 v0.2.5](https://github.com/sgarcia87/iam-certified-reasoning/tree/f94dc48b472da3502fa351fba62dd63ca9a0c46e/integration), consultas y certificados estructurados. [RC7.9 experimental](https://github.com/sgarcia87/iam-certified-reasoning/tree/137738639339637e1ebf9b5a2646551d79cfc8b1/candidates/rc7.9-recursive-preview-2026-12-07). |
| [padic-theta-observability](https://github.com/sgarcia87/padic-theta-observability) | Manuscrito theta, verificadores, resultados, auditorías y bibliografía. Canonical desde v0.1.6. |
| [observa-lab](https://github.com/sgarcia87/observa-lab) | Auditoría experimental, identificabilidad e incertidumbre. [Motor v0.1.0](https://github.com/sgarcia87/observa-lab/tree/88747d81ca398ab51e519b207d9b3b6b622fa8e7/engine) de ajuste, calibración y diseño de medición; datos de terceros excluidos. [Pilotos posteriores](https://github.com/sgarcia87/observa-lab/tree/1b7246334ad7add175d2a2e6bc9ba09ad24ec7de/research/2026-12-07). |
| [elliptic-fourier-duality](https://github.com/sgarcia87/elliptic-fourier-duality) | Fourier y obstrucciones a levantamientos; preserva las versiones citadas de theta. |
| [relational-geometry-observability](https://github.com/sgarcia87/relational-geometry-observability) | Investigación matemática de observadores, equivalencia, momentos y reconstrucción. |
| [modular-homometry](https://github.com/sgarcia87/modular-homometry) | Familias de indistinguibilidad modular. |
| [spectral-detection-horizons](https://github.com/sgarcia87/spectral-detection-horizons) | Horizontes de observación y transporte local condicional; sin prueba de RH. |
| [cosmological-homometry](https://github.com/sgarcia87/cosmological-homometry) | Línea independiente de modelos inversos relacionados; no inferir por ello una teoría física validada. |
| [musical-reconstruction-ambiguity](https://github.com/sgarcia87/musical-reconstruction-ambiguity) | Reconstrucción musical mediante fragmentos. |
| [Structural-Coherence-Audit](https://github.com/sgarcia87/Structural-Coherence-Audit) y [Semantic-Diffraction-in-Conceptual-Graphs](https://github.com/sgarcia87/Semantic-Diffraction-in-Conceptual-Graphs) | Estudios relacionados de grafos y semántica; no son el motor certificado. |

Otros repositorios especializados de geometría, Q12, tríadas y cubos conservan su independencia. No se han reorganizado ni revalidado en este cambio. No es necesario crear un repositorio por cada fase.

## Inventario funcional

| Módulos | Función principal | Estado |
|---|---|---|
| M1–M3 | Certificados algebraicos, procedencia, restricciones y levantamientos modulares | Capacidad principal integrada; experimentos auxiliares conservados aparte |
| M4–M6 | Elección de observaciones, errores acotados, fallos compartidos y fiabilidad/calibración | Capacidad principal integrada; experimentos auxiliares conservados aparte |
| M7–M8 | Reconstrucción homométrica, estudios theta y certificados de primalidad | Planificación, homometría y primalidad integradas; derivaciones theta publicadas aparte |
| M9–M10 | Momentos condicionados, leyes conjuntas, cotas exactas y diseño de observaciones | Capacidad principal integrada; experimentos auxiliares conservados aparte |
| M11 | Aprendizaje del orden de consultas a partir de certificación | Capacidad principal integrada; experimentos auxiliares conservados aparte |
| M12 | Formalización controlada y certificados vinculados al enunciado | Entrada estructurada y lector controlado integrados; lenguaje libre no certificado |

No debe importarse todo el código de los paquetes de manera indiscriminada. Primero inventariar fuentes, dependencias, licencias, formatos, pruebas y resultados negativos; después extraer componentes independientes y comprobar compatibilidad de interfaces. Evitar resultados repetidos, claves, modelos o datos de terceros sin autorización.

## Migración verificada

| Destino | Versión inicial comprobada |
|---|---|
| Theta | [Migración v0.1.6](https://github.com/sgarcia87/padic-theta-observability/tree/b01a35a062d8df8b60af1aa52ee6f5c267b7d11f): manuscritos, 14 archivos de origen conservados íntegramente (incluido el aviso de derechos), verificadores y manifiesto de 19 entradas. |
| Motor certificado | [Componente M12](https://github.com/sgarcia87/iam-certified-reasoning/tree/a455f3bac5e0f78b7e30aa550d244b393c8915b1): motor y lector originales, gramática histórica extraída, test_core.py con 2.000 comprobaciones aritméticas y controles de procedencia, dos notas públicas de IA_m. |
| ObservaLab | [Informe inicial](https://github.com/sgarcia87/observa-lab/tree/8df7c9f0b3db8b4d54643cecb236e86b079ea480): piloto de grafito y procedencia, con limitaciones de reproducción sin los paquetes privados. |

Las tres antiguas rutas documentales en IA_m son referencias a sus nuevos destinos, no copias activas. Sus contenidos originales siguen en el historial y los destinos mantienen las notas copiadas byte a byte. El paquete theta preparado para Zenodo permanece como instantánea histórica; no se ha creado ni modificado un depósito o DOI en esta migración.

## Actualización verificada

- [Motor M1–M12 v0.2.0](https://github.com/sgarcia87/iam-certified-reasoning/tree/c3bc05f29c0c85b6b23ac62948a1f5216490d455/integration): interfaz, módulos aislados y controles de integración.
- [ObservaLab ejecutable v0.1.0](https://github.com/sgarcia87/observa-lab/tree/88747d81ca398ab51e519b207d9b3b6b622fa8e7/engine): ajuste, calibración y certificados racionales de diseño lineal.
- [Seguimiento analítico theta](https://github.com/sgarcia87/padic-theta-observability/blob/6f90a57bea0ab150390eac20dc275018e4d17269/docs/ALL_ORDER_AUDIT.md): cotas a todos los órdenes y regresiones; revisión humana/formal pendiente.
- [Theta: consolidación de nuevas clases de primos](https://github.com/sgarcia87/padic-theta-observability/blob/d821a731f362ccd3e3262218d974f0508e2a384e/research/prime-classes/CONSOLIDATION.md): extensión de trabajo separada del manuscrito v0.1.6. Integralidad sin escala exactamente para p=1 mod d; óptimo de un término en la rama invisible no excepcional; grado óptimo dp ceil(p/d) en la excepcional y cuatro términos si d<p<2d. La frontera de Pareto (2350,10), (2820,9) para (d,p)=(10,47) separa grado y soporte. Una nueva cota excluye cuatro términos en p>=2d salvo una subfamilia aritmética explícita. Fórmula general de soporte, clases visibles restantes, revisión externa y prioridad pendientes.
- [Poda y transporte local](https://github.com/sgarcia87/spectral-detection-horizons/blob/3d950ef3f7b2f2174467cb1f9afd00cceb19131c/docs/LOCAL_COMPRESSION.md): localización bajo borrados dispersos, transporte para ordenadas distintas y presupuesto uniforme de compresión. Aplicabilidad a ζ no establecida.

## Evidencia y límites

- [Verificación formal de observabilidad adaptativa en Lean](https://github.com/sgarcia87/iam-certified-reasoning/tree/107757afef7f51e2b1e03cee29f39bb1d07cf027/formal/lean): el teorema `minimum_five_or_six` establece el mínimo exacto de cinco o seis consultas para seis sondas afines de pendientes distintas, costes unitarios, una máscara de hasta dos fallos, las tres parejas obligatorias y fallos individuales admitidos. Seis módulos, 69 declaraciones de teorema y 30 dependencias de axiomas revisadas en [la ejecución satisfactoria](https://github.com/sgarcia87/iam-certified-reasoning/actions/runs/47718670186), sin `sorryAx` ni axiomas de evaluación nativa detectados. Formalización de los enunciados, no certificación del código Python, rc2 ni theta. Revisión humana y prioridad pendientes.

- [Benchmark theta](https://github.com/sgarcia87/iam-certified-reasoning/blob/a455f3bac5e0f78b7e30aa550d244b393c8915b1/docs/BENCHMARK_THETA.md): control exacto empatado, cobertura lingüística limitada.
- [Formalización M12](https://github.com/sgarcia87/iam-certified-reasoning/blob/a455f3bac5e0f78b7e30aa550d244b393c8915b1/docs/FORMALIZACION_M12.md): la política determinista precede a la propuesta neuronal; las pruebas sintéticas no prueban comprensión general.
- [Grafito medido](https://github.com/sgarcia87/observa-lab/blob/8df7c9f0b3db8b4d54643cecb236e86b079ea480/docs/OBSERVA_LAB_GRAFITO.md): comparación de modelos rivales dentro de cada curva. No hay identificación robusta ni servicio industrial validado.
- [Theta v0.1.6](https://github.com/sgarcia87/padic-theta-observability/blob/b01a35a062d8df8b60af1aa52ee6f5c267b7d11f/docs/THETA_CONSOLIDATED.md) y [estado de auditoría](https://github.com/sgarcia87/padic-theta-observability/blob/b01a35a062d8df8b60af1aa52ee6f5c267b7d11f/docs/THETA_AUDIT.md): revisión humana/formal completa y prioridad bibliográfica pendientes.
- [Observabilidad no lineal](https://github.com/sgarcia87/relational-geometry-observability/blob/cd85e19394fe6f5e553b399511b5e1fd9135f073/extensions/nonlinear-observability/README.md): distinción entre fibras de estados, observaciones agregadas y leyes conjuntas.

Las conclusiones físicas o filosóficas no se deducen automáticamente de los modelos matemáticos. Los resultados negativos y las abstenciones deben permanecer visibles.

## Extensión v0.2.1

[Observación lineal escalable y ciclo de medición](https://github.com/sgarcia87/iam-certified-reasoning/blob/22bc806972d387548ba0d95b33424ae70cb2c050/integration/tests/scalable_observation/README.md), en M1. La interfaz v0.2.1 verifica también los 19 registros congelados de v0.2.0. No se afirma integración semántica general ni optimalidad sin completar la búsqueda.

## Extensión v0.2.2

[Certificados por lotes y propuestas de primalidad](https://github.com/sgarcia87/iam-certified-reasoning/blob/3d75fb8b04f92706e8f293bfd3d45bf45d8dd83c/integration/tests/sympy_comparison/README.md). El motor reutiliza una reducción de las premisas para varias conclusiones afines, ofrece una opción de eliminación vectorizada exacta y acepta candidatos y factores propuestos sin renunciar a testigos del intervalo completo. Se preservan los resultados negativos y abstenciones de la comparación reproducida con SymPy; no hay una ventaja universal frente a otros métodos convencionales.

## Extensión v0.2.3

[Planificación robusta por fuentes y decodificación](https://github.com/sgarcia87/iam-certified-reasoning/blob/1567ace5e56d000507d70d652e83463e00ec4deb/integration/tests/robust_observation/README.md). El motor conserva las diferencias de supervivencia entre lecturas algebraicamente equivalentes. Las restricciones solapadas se resuelven mediante cortes y certificados de exclusión; las separables mediante subplanes afines. Los reportes parciales producen un valor identificado, dos estados compatibles con objetivos distintos o certificados de incompatibilidad por rama. Garantías condicionadas a las máscaras declaradas; la búsqueda incompleta devuelve cotas, no un falso óptimo. Se mantiene la compatibilidad con los registros anteriores comprobados.

## Extensión v0.2.4

[Adaptación de coste óptimo](https://github.com/sgarcia87/iam-certified-reasoning/blob/8929bdf06d3d6cbb3155d6c4a5d51fe66be7495f/integration/tests/adaptive_repeats/README.md) y [pistas recursivas de primalidad](https://github.com/sgarcia87/iam-certified-reasoning/blob/8929bdf06d3d6cbb3155d6c4a5d51fe66be7495f/integration/tests/recursive_hints/README.md). Se integra un óptimo minimax cerrado para coordenadas independientes con réplicas completas: vale tanto con errores individuales como con un presupuesto de fuentes defectuosas en una cuadrícula completa. La extensión excluye fuentes únicamente tras una contradicción con un valor certificado. La prueba general para catálogos mixtos o causas solapadas sigue pendiente; los planificadores M5/M6 conservan su dominio finito. M8 usa tablas de factores descendientes sin modificar el verificador de Pocklington; 24 regresiones dirigidas pasan en modo offline. Se verifican 19 registros congelados y cinco ejemplos de versiones anteriores. El nuevo resultado matemático requiere revisión humana/formal y bibliográfica; no se afirma prioridad ni superioridad general.

## Extensión v0.2.5

[Adaptación bajo cobertura parcial y catálogo mixto](https://github.com/sgarcia87/iam-certified-reasoning/blob/f94dc48b472da3502fa351fba62dd63ca9a0c46e/integration/tests/adaptive_partial_sources/README.md). El óptimo minimax cerrado de v0.2.4 no requiere un grafo completo: los conjuntos de fuentes pueden diferir, ser disjuntos o tener réplicas extra, si cada coordenada libre posee al menos 2t+1 fuentes y el presupuesto de fallos es global. La operación adicional comprueba esas hipótesis, entrega un contraejemplo para cobertura insuficiente desde el historial vacío y recertifica prefijos de la política. Se reproduce la nueva prueba original (390.241 escenarios) y se comprueba por enumeración independiente un caso mixto sin direcciones triplicadas, utilizando M6 para resolver el minimax finito. Añadir una causa común puede destruir la identificabilidad completa. No se ha resuelto la caracterización general ni el ruido continuo; falta revisión externa y prioridad bibliográfica.

## Investigación abierta: frontera geométrica de fallos mixtos (6 de diciembre de 2026)

[Experimento y certificados](https://github.com/sgarcia87/iam-certified-reasoning/blob/b15ef149973c989306741798b85d04a0f353b609/research/mixed-source-geometry/README.md), rama de investigación de iam-certified-reasoning sobre la base v0.2.5. No es una nueva versión de integración. El piloto compara las 4.096 familias de fallo por catálogo, manteniendo las tres parejas internas de fuente y variando las doce parejas cruzadas; cada reporte admite errores dentro de una sola pareja permitida o sus subconjuntos, no fallos simultáneos de parejas distintas. En el testigo F₁₁, el mismo matroide uniforme de rango dos y la misma familia de fallos no determinan el óptimo adaptativo: cinco frente a seis consultas, con óptimo fijo seis en ambos. El informe enlazado documenta los algoritmos, controles y límites. No se deduce una ley general de la geometría ni una ventaja industrial.

Responsabilidad: el código y los certificados permanecen en iam-certified-reasoning; relational-geometry-observability registra la conexión matemática por referencia, e IA_m conserva el índice y el estado. En esa fase, ObservaLab permaneció sin cambios: su incertidumbre instrumental continua requiere un modelo y validación propios. Los pilotos posteriores se enlazan en el índice de consolidación. Pendientes: auditoría independiente por otro agente/humano, revisión bibliográfica y búsqueda de invariantes proyectivos o criterios más baratos que el minimax completo.

## Próximos pasos

1. Mantener la integración estable v0.2.5; investigar y auditar la frontera geométrica antes de cualquier migración, y avanzar hacia composición explícita entre dominios con pruebas independientes.
2. Mantener el manuscrito theta y sus verificadores en padic-theta-observability, con revisión matemática y bibliográfica antes de reivindicar novedad.
3. Validar ObservaLab v0.1.0 en nuevas mediciones con incertidumbre instrumental justificada y datos accesibles; separar evidencia científica de validación comercial.
4. Mantener IA_m como índice y arquitectura; enlazar versiones precisas, sin copiar de nuevo los informes de otras líneas.

La [rama histórica](https://github.com/sgarcia87/IA_m/tree/legacy/semantic-prototype) no debe recibir nuevas versiones del motor. El código original es un antecedente, no una dependencia del nuevo diseño.

## Política de actualización

Un avance publicado debe especificar qué cambió, qué modelo y alcance se utilizaron, qué control se aplicó, qué resultados se reprodujeron y qué sigue pendiente. Los manifiestos, metadatos de citación y referencias versionadas deben mantenerse coherentes cuando corresponda. No convertir una prueba finita en un teorema por acumulación de ensayos, ni una auditoría asistida por IA en arbitraje humano.

## Continuidad — 8 de diciembre de 2026

- [Observa Lab: consolidación cristalográfica experimental](https://github.com/sgarcia87/observa-lab/tree/fe6f3c30e3ff41850475a58e17bef441175109da/research/2026-12-08/crystallography-preview) (privado): cadena de cinco paquetes congelados con 282 hashes, interfaz común de verificación y reproducción, 5/5 fases reproducidas y 10/10 rutas comprobadas. La distinción entre observadores y las limitaciones de difracción de polvo se conservan; DIFFaX/FAULTS y validación experimental independiente siguen pendientes.
- [Horizontes: ζ y ventanas de primos](https://github.com/sgarcia87/spectral-detection-horizons/tree/983ed170f8b9a5b7e70ccb6ad4e915202c7856d0/research/zeta-prime-windows-2026-12-08): revisión condicional del transporte de e/4 y una línea separada de cancelación cuadrática aritmética. Los 65 intervalos archivados y las 13 escalas numéricas son evidencia finita; no prueban RH. La nota privada no se deposita íntegramente.
- IAMath RC7.9 y los teoremas de homometría conservan sus propios ámbitos. No se ha modificado la integración estable ni se confunde el lanzador de Observa Lab con el supervisor oficial de IAMath. Las ramas experimentales son puntos de recuperación versionados; no se ha cambiado Zenodo.

[Avance de Horizontes: ventanas certificadas](https://github.com/sgarcia87/spectral-detection-horizons/tree/983ed170f8b9a5b7e70ccb6ad4e915202c7856d0/research/zeta-prime-windows-2026-12-08/window-certified): 13 escalas recalculadas con intervalos enteros, 1.641.566 segmentos, contraste independiente en cuatro escalas y control negativo de densidad independiente. Evidencia finita; no demostración de RH ni de la cancelación aritmética uniforme. Punto de recuperación: `983ed170f8b9a5b7e70ccb6ad4e915202c7856d0`.


### Punto de recuperación de las líneas activas — cierre del 8 de diciembre de 2026

| Línea | Revisión fijada | Alcance y siguiente paso |
|---|---|---|
| [Horizontes: sector Z y banda centrada](https://github.com/sgarcia87/spectral-detection-horizons/tree/99912f3963d4037d6f7bb3fd07a4d90536e9f248/research/zeta-prime-windows-2026-12-08/centered-z) | `99912f3963d4037d6f7bb3fd07a4d90536e9f248` | Diagnóstico autónomo de 13 ventanas; controlar las sumas cortas moduladas con signos. No se ha cerrado Z ni la primera banda, y no se ha demostrado RH. |
| [IAMath Observability: controles aritméticos externos](https://github.com/sgarcia87/iam-certified-reasoning/tree/1fddee1cd2495aec78b36cd4d0c210378dfaacd2/research/observability-arithmetic-2026-12-08) | `1fddee1cd2495aec78b36cd4d0c210378dfaacd2` | Banco separado: 1.000 identidades finitas, 945 en soporte, tres mutaciones rechazadas y dos controles racionales. Definir contrato de hipótesis antes de integrar. RC7.9 permanece intacta. |
| [Observa Lab: contraste DFQ retrospectivo](https://github.com/sgarcia87/observa-lab/tree/ad5da68fa3718c65f47bc7c3075f6c7b242a9618/research/2026-12-08/dfq-retrospective) (privado) | `ad5da68fa3718c65f47bc7c3075f6c7b242a9618` | Código y resumen archivado; faltan los cuatro perfiles de entrada. No es una reproducción nueva, recomendación de adquisición ni identificación estructural. |

Índices actualizados en las ramas principales: [Horizontes](https://github.com/sgarcia87/spectral-detection-horizons/commit/2b1fe8ea10cf8a7997794fc20eb9b1659db9f57d), [IAMath](https://github.com/sgarcia87/iam-certified-reasoning/commit/dae0715dff40c006a85e624064db21d8faed00d1), [Observa Lab](https://github.com/sgarcia87/observa-lab/commit/864d11276fe4835a528d538dc96eccbee4e86c64). Las notas para revisión humana, los informes privados del auditor y la cadena íntegra de ZIP se conservan en el respaldo privado del propietario; no se redistribuyen aquí. La revisión de A–D asistida por IA no es arbitraje humano ni se extiende a G o Z. Se mantienen los motores estables, las licencias, las líneas archivadas y los depósitos Zenodo existentes.
