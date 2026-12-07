# IA_m

**Investigación sobre observabilidad, representación del conocimiento y razonamiento verificable.**

*Research on observability, knowledge representation and verifiable reasoning.*

IA_m es un proyecto de investigación dirigido por **Sergi Garcia Mecinas**. Estudia cómo cambia el conocimiento disponible según la manera de representar y observar un problema, cómo identificar aquello que la evidencia no permite distinguir y cómo diseñar observaciones que reduzcan esa incertidumbre.

Su origen es la investigación sobre dualidad, equilibrio y síntesis recogida en *La Realidad*. Esas ideas constituyen una motivación conceptual; las afirmaciones científicas actuales se apoyan en modelos explícitos, demostraciones, experimentos reproducibles y controles independientes, no en analogías por sí solas.

## El problema central

Dado un conjunto de estados admisibles, unas observaciones y una propiedad de interés, queremos saber qué conclusiones están determinadas, qué alternativas siguen siendo compatibles, qué mediciones adicionales permitirían distinguirlas y qué representación reduce la complejidad sin perder las garantías necesarias.

IA_m pretende conectar esas preguntas con mecanismos de aprendizaje y revisión del conocimiento. No presupone que una representación geométrica sea mejor que un método convencional: debe demostrarlo mediante comparaciones.

## Repositorios activos

| Repositorio | Función y estado |
|---|---|
| **IA_m** (este repositorio) | Proyecto central: arquitectura conceptual, índice y criterios de evaluación. |
| [iam-certified-reasoning](https://github.com/sgarcia87/iam-certified-reasoning) | Motor certificado v0.2.5. [Interfaz ejecutable M1–M12](https://github.com/sgarcia87/iam-certified-reasoning/tree/f94dc48b472da3502fa351fba62dd63ca9a0c46e/integration), verificadores y pruebas de compatibilidad; no composición autónoma general. [RC6 experimental](https://github.com/sgarcia87/iam-certified-reasoning/tree/d0f3647a4fa50a2a499af404fba8f75fefc97f9f/candidates/rc6-continuous-preview-2026-12-07). |
| [padic-theta-observability](https://github.com/sgarcia87/padic-theta-observability) | Investigación theta consolidada v0.1.6 y [seguimiento analítico](https://github.com/sgarcia87/padic-theta-observability/blob/6f90a57bea0ab150390eac20dc275018e4d17269/docs/ALL_ORDER_AUDIT.md). Revisión humana/formal y prioridad pendientes. |
| [observa-lab](https://github.com/sgarcia87/observa-lab) | Auditoría experimental, [motor v0.1.0](https://github.com/sgarcia87/observa-lab/tree/88747d81ca398ab51e519b207d9b3b6b622fa8e7/engine) de ajuste, calibración y diseño exacto de sondas lineales. Datos de terceros no redistribuidos. |
| [relational-geometry-observability](https://github.com/sgarcia87/relational-geometry-observability) | Modelos de observación, equivalencia e información perdida. |
| [elliptic-fourier-duality](https://github.com/sgarcia87/elliptic-fourier-duality) | Fourier y levantamientos p-ádicos. Conserva las antiguas versiones de theta como antecedente. |
| [modular-homometry](https://github.com/sgarcia87/modular-homometry) | Familias matemáticas de indistinguibilidad modular y diseño de sondas de fase. |
| [cosmological-homometry](https://github.com/sgarcia87/cosmological-homometry) | Ambigüedad de modelos FLRW prescritos y observación relativa de fase. |
| [spectral-detection-horizons](https://github.com/sgarcia87/spectral-detection-horizons) | Horizontes finitos y transporte local condicional en modelos de cuantiles; no prueba de RH. |

El [mapa de investigación](docs/RESEARCH_MAP.md) contiene el reparto, la procedencia y el estado de cada migración.

## Consolidación de investigación — 7 de diciembre de 2026

Las versiones estables se conservan. Las siguientes instantáneas de investigación incluyen fuentes, evidencia y límites; no son nuevas versiones estables, arbitraje humano ni reivindicaciones de prioridad.

| Línea | Entrega versionada |
|---|---|
| **IAMath RC6 Continuous Preview** | [Candidata completa, código y auditorías](https://github.com/sgarcia87/iam-certified-reasoning/tree/d0f3647a4fa50a2a499af404fba8f75fefc97f9f/candidates/rc6-continuous-preview-2026-12-07); [ZIP exacto](https://github.com/sgarcia87/iam-certified-reasoning/blob/d0f3647a4fa50a2a499af404fba8f75fefc97f9f/candidates/rc6-continuous-preview-2026-12-07/IA_m_v0.3.0-rc6-continuous-preview.zip). RC5: momentos exactos, bandas, incompatibilidad y selector conjunto de fase/momentos. RC6: hasta dos lecturas adaptativas continuas y planes fijos con errores politópicos, certificados de coste mínimo. 789 archivos, 788 hashes; [ensamblaje e integridad en CI](https://github.com/sgarcia87/iam-certified-reasoning/actions/runs/47862914029). Regresión histórica completa en RC5, parcial en RC6 por agotamiento de tiempo; versión estable v0.2.5 intacta. |
| IAMath rc3 y rc4 experimental | [Candidatas completas y fuentes de revisión](https://github.com/sgarcia87/iam-certified-reasoning/tree/71b2764c254e0b2bc71e427ae7197c092391999c/candidates/rc4-experimental-2026-12-07): rc3 congelada, M01 estricto y supervisado, M09 racional exacto y respaldo acotado. [Integridad en CI](https://github.com/sgarcia87/iam-certified-reasoning/actions/runs/47836853557): 425 y 486 hashes de manifiesto, los 426 archivos de rc3 intactos en rc4. |
| M8 y observabilidad formal | [Híbrido elíptico/Pocklington en Lean](https://github.com/sgarcia87/iam-certified-reasoning/tree/7c0498f59351b0f144e500e03324b289ecf5eab2/formal/m8), [ejecución satisfactoria de 601 cifras](https://github.com/sgarcia87/iam-certified-reasoning/actions/runs/47725394414) y [mínimo de cinco o seis consultas](https://github.com/sgarcia87/iam-certified-reasoning/tree/107757afef7f51e2b1e03cee29f39bb1d07cf027/formal/lean). Son las garantías del modelo y del comprobador Lean correspondientes, no una formalización de todo IAMath. |
| Homometría matemática | [Fases invisibles, ruido y selector óptimo](https://github.com/sgarcia87/modular-homometry/tree/9e0be43b238265231cb4e505010ae8642be60317/research/phase-probes-2026-12-07): separación fija y adaptativa de hipótesis con costes y error angular acotado. Deriva en bosque, alfabeto finito para la adaptación; no sensibilidad instrumental demostrada. |
| Homometría cosmológica | [Tres y seis modos y controles de fase](https://github.com/sgarcia87/cosmological-homometry/tree/14d38e8e106eb17b6cd52bcd25aed5b748ac8d46/research/phase-observability-2026-12-07): modelos FLRW prescritos; mejora de contraste al añadir modos, pero señal extremadamente pequeña en el catálogo grande. No nueva teoría gravitatoria. |
| Observa Lab | [Piloto Georgia, anatasa y estabilidad](https://github.com/sgarcia87/observa-lab/tree/1d2e49b376c7851bfac162b8862efaa6dac6a8f4/research/georgia-2026-12-07) (repositorio privado): cambia el modelo preferido entre regiones de ajuste y validación. No identificación estructural ni homometría exacta demostrada; datos originales de Li3YCl6 pendientes. |

**Precaución de uso:** el verificador M01 antiguo de rc3 admite un contraejemplo con testigos flotantes. La candidata rc4 introduce comprobación entera estricta para M01 lineal y M09 exacto con trazabilidad de la transformación; no debe interpretarse como una corrección de todos los módulos heredados ni un entorno de seguridad completo. Las pruebas internas de rc4 incluyen 144 ejecuciones históricas M01, 319 certificaciones M09, 96 peticiones nuevas mixtas y 1.245 mutaciones rechazadas. La mejora de latencia procede de reutilizar procesos; M8 sigue siendo más lento que PARI con testigos equivalentes. Evaluación externa, revisión formal de las nuevas protecciones y calibración experimental siguen pendientes. No se ha actualizado Zenodo.

**Alcance de RC6:** 9.786 contrastes exactos del prototipo y 80 modelos de referencia adicionales (30 fronteras); ejemplos sintéticos con costes fijo/adaptativo 3/2 y 5/3. Las rutas de adaptación continua (hasta dos lecturas, errores separados) y de planes fijos con errores compartidos/politópicos aún no están unificadas. La auditoría RC6 conserva la regresión histórica RC5 y reproduce una parte directamente; no acredita nueva regresión completa, validación instrumental, formalización integral ni evaluación ciega externa. Zenodo permanece sin cambios.

## Resultados y alcance

- [Verificación formal de observabilidad adaptativa en Lean](https://github.com/sgarcia87/iam-certified-reasoning/tree/107757afef7f51e2b1e03cee29f39bb1d07cf027/formal/lean): el teorema `minimum_five_or_six` establece el mínimo exacto de cinco o seis consultas para seis sondas afines de pendientes distintas, costes unitarios, una máscara de hasta dos fallos, las tres parejas obligatorias y fallos individuales admitidos. Seis módulos, 69 declaraciones de teorema y 30 dependencias de axiomas revisadas en [la ejecución satisfactoria](https://github.com/sgarcia87/iam-certified-reasoning/actions/runs/47718670186), sin `sorryAx` ni axiomas de evaluación nativa detectados. Formalización de los enunciados, no certificación del código Python, rc2 ni theta. Revisión humana y prioridad pendientes.

- [Frontera geométrica de fallos mixtos — investigación en curso](https://github.com/sgarcia87/iam-certified-reasoning/blob/b15ef149973c989306741798b85d04a0f353b609/research/mixed-source-geometry/README.md): piloto finito separado de la integración estable v0.2.5. En F₁₁, dos catálogos de seis sondas lineales con igual matroide de rango, objetivo y familia de nueve parejas de fallo admitidas tienen óptimo fijo seis, pero óptimos adaptativos cinco y seis, respectivamente. El censo documenta 20.480 decisiones en cinco catálogos; el testigo dispone de una política explícita y un comprobador de colisiones. El resultado depende del modelo adversarial discreto declarado; falta auditoría externa, caracterización general y revisión de prioridad. No se ha incorporado al motor ni validado con sensores reales.

- [Adaptación con cobertura parcial v0.2.5](https://github.com/sgarcia87/iam-certified-reasoning/blob/f94dc48b472da3502fa351fba62dd63ca9a0c46e/integration/tests/adaptive_partial_sources/README.md): bajo las hipótesis afines independientes y costes por coordenada, basta que cada coordenada tenga al menos 2t+1 fuentes distintas con un presupuesto global de t fuentes defectuosas. El óptimo ponderado anterior se conserva incluso para conjuntos de fuentes disjuntos; la cobertura insuficiente produce una colisión explícita. 78 comparaciones finitas (38 resolubles, 40 imposibles), 3.864 reportes, 3.334 prefijos y 3.490 mutaciones inválidas rechazadas. Ejemplo mixto F2 certificado con M6: 6 consultas fijas frente a 5 adaptativas; una causa común adicional invalida la garantía incluso con las siete disponibles. No se afirma una caracterización general de catálogos mixtos.

- [Adaptación con coste óptimo y fuentes completas v0.2.4](https://github.com/sgarcia87/iam-certified-reasoning/blob/8929bdf06d3d6cbb3155d6c4a5d51fe66be7495f/integration/tests/adaptive_repeats/README.md): el óptimo ponderado para coordenadas afines independientes con réplicas se extiende a una cuadrícula completa de fuentes, bajo un presupuesto de fuentes enteras defectuosas. El motor comprueba la libertad de las coordenadas y recertifica cada historial de la política. 60 comparaciones minimax, 6.410 reportes, 39.026 prefijos y 300 casos afines; 3.068 mutaciones rechazadas. No cubre causas comunes solapadas, catálogos arbitrarios ni ruido continuo.
- [Primalidad con pistas recursivas](https://github.com/sgarcia87/iam-certified-reasoning/blob/8929bdf06d3d6cbb3155d6c4a5d51fe66be7495f/integration/tests/recursive_hints/README.md): 24 cadenas dirigidas y sus intervalos de siguiente primo certificados sin importar SymPy, conservando el verificador anterior. Las pistas completas no resuelven la búsqueda de factores desconocidos ni las 31 abstenciones históricas.

- [Observación robusta v0.2.3](https://github.com/sgarcia87/iam-certified-reasoning/blob/1567ace5e56d000507d70d652e83463e00ec4deb/integration/tests/robust_observation/README.md): planificación fija y decodificación con máscaras de fallo declaradas, incluidas fuentes completas y causas comunes. 1.000 planes y 3.000 reportes comprobados por enumeración de estados, 4.002 mutaciones inválidas rechazadas, óptimos de tres y seis lecturas en catálogos redundantes de 96 y 480 sondas. Se revisaron las 23 mutaciones aceptadas del informe previo de Claude: 22 testigos equivalentes o alternativos válidos y un contador diagnóstico no vinculante. No se afirma optimalidad adaptativa, detección autónoma de fallos ni tratamiento de ruido continuo.

- [Comparativa con SymPy y certificación por lotes v0.2.2](https://github.com/sgarcia87/iam-certified-reasoning/blob/3d75fb8b04f92706e8f293bfd3d45bf45d8dd83c/integration/tests/sympy_comparison/README.md): 1.652 casos reproducidos (1.596 certificados, 24 abstenciones compartidas y 32 adicionales). Ventaja de generación local frente a SymPy 1.14 en álgebra modular; NumPy exacto supera al motor original en dimensiones grandes. Reutilización de premisas y certificado del siguiente primo mediante propuestas de factores no confiables. No se afirma superioridad general.

- [Observación lineal escalable v0.2.1](https://github.com/sgarcia87/iam-certified-reasoning/blob/22bc806972d387548ba0d95b33424ae70cb2c050/integration/tests/scalable_observation/README.md): búsqueda exacta por cardinalidad y coste o cotas verificadas, actualización con nuevas lecturas, detección de contradicciones. 1.600 enumeraciones independientes de estados, 180 casos construidos y dos catálogos de 20.000 lecturas. El límite adaptativo solo vale para el modelo afín exacto.

- [ObservaLab v0.1.0](https://github.com/sgarcia87/observa-lab/tree/88747d81ca398ab51e519b207d9b3b6b622fa8e7/engine): siete controles numéricos, 36 casos exactos de diseño y seis mutaciones rechazadas; la calibración del modelo no lineal usa aritmética flotante y no certifica una estructura física.
- [Theta: seguimiento de auditoría](https://github.com/sgarcia87/padic-theta-observability/blob/6f90a57bea0ab150390eac20dc275018e4d17269/docs/ALL_ORDER_AUDIT.md): revisión de cotas infinitas, minimalidad y levantamientos de precisión, 50.977 comprobaciones adicionales de valoración.
- [Theta: consolidación de nuevas clases de primos](https://github.com/sgarcia87/padic-theta-observability/blob/d821a731f362ccd3e3262218d974f0508e2a384e/research/prime-classes/CONSOLIDATION.md): extensión de trabajo separada del manuscrito v0.1.6. Integralidad sin escala exactamente para p=1 mod d; óptimo de un término en la rama invisible no excepcional; grado óptimo dp ceil(p/d) en la excepcional y cuatro términos si d<p<2d. La frontera de Pareto (2350,10), (2820,9) para (d,p)=(10,47) separa grado y soporte. Una nueva cota excluye cuatro términos en p>=2d salvo una subfamilia aritmética explícita. Fórmula general de soporte, clases visibles restantes, revisión externa y prioridad pendientes.
- [Horizontes: poda y transporte local](https://github.com/sgarcia87/spectral-detection-horizons/blob/3d950ef3f7b2f2174467cb1f9afd00cceb19131c/docs/LOCAL_COMPRESSION.md): revisión condicional de localización y presupuesto local de compresión, 184.800 comparaciones racionales. No se ha establecido la condición para ζ.

- [Benchmark matemático theta](https://github.com/sgarcia87/iam-certified-reasoning/blob/a455f3bac5e0f78b7e30aa550d244b393c8915b1/docs/BENCHMARK_THETA.md): 40/40 en casos controlados, igual que el control exacto; fuera de alcance en ocho reformulaciones.
- [Formalización controlada M12](https://github.com/sgarcia87/iam-certified-reasoning/blob/a455f3bac5e0f78b7e30aa550d244b393c8915b1/docs/FORMALIZACION_M12.md): se bloquearon cinco errores de traducción en 36 frases; persisten límites de comprensión libre. El componente publicado incluye una prueba de migración de 2.000 casos aritméticos.
- [Manuscrito theta v0.1.6](https://github.com/sgarcia87/padic-theta-observability/blob/b01a35a062d8df8b60af1aa52ee6f5c267b7d11f/docs/THETA_CONSOLIDATED.md): mínimos de corrección, coordenadas óptimas, precisión, soportes y reparación del fallo tardío. No equivale a arbitraje humano ni formal.
- [Auditoría de grafito medido](https://github.com/sgarcia87/observa-lab/blob/8df7c9f0b3db8b4d54643cecb236e86b079ea480/docs/OBSERVA_LAB_GRAFITO.md): ventajas predictivas localizadas, sin identificación estructural robusta.

El programa histórico de expansión semántica con GPT, embeddings, dualidades y grafos queda separado de la línea vigente. Los experimentos posteriores no demostraron superioridad general de las construcciones geométricas sobre los controles convencionales.

Los prototipos M1–M12 estudian certificación algebraica, observaciones agregadas, planificación adaptativa, fallos compartidos, aprendizaje de fiabilidad y formalización controlada. Las capacidades principales comparten una [interfaz estructurada de consultas y certificados](https://github.com/sgarcia87/iam-certified-reasoning/tree/c3bc05f29c0c85b6b23ac62948a1f5216490d455/integration) con backends aislados. Pruebas: 19 ejemplos verificados, 38 mutaciones rechazadas, 32 decisiones cruzadas en 8 tablas y un certificado M9/M10 idéntico. **No es una integración semántica general ni un sistema autónomo de producción.** Los experimentos subsidiarios conservan sus propios ámbitos.

## Documentación

- [Arquitectura de investigación y contrato de validación](docs/ARCHITECTURE.md)
- [Mapa de repositorios, resultados y próximos pasos](docs/RESEARCH_MAP.md)
- [Archivo histórico y trazabilidad](docs/LEGACY.md)

La arquitectura describe el objetivo y las interfaces conceptuales, no funcionalidades que ya estén integradas. Una demostración correcta no certifica por sí sola la traducción del enunciado; una mejora de ajuste no identifica por sí sola la estructura física.

## Cómo contribuir

Son especialmente útiles los contraejemplos, las reproducciones independientes, las comparaciones con métodos convencionales y las evaluaciones sobre datos no utilizados para construir las reglas. Las incidencias deben incluir el caso reproducible, la versión y las hipótesis.

## Autoría y licencias

Dirección y autoría original: **Sergi Garcia Mecinas**. Investigación, programación y revisión asistidas por ChatGPT y Claude en los trabajos recientes.

Se conservan las licencias originales: [MIT para el código histórico](LICENSE%20MIT) y [CC BY-SA 4.0 para el contenido no-código de IA_m](LICENSE-CC-BY-SA-4.0.txt). Los repositorios relacionados mantienen sus propias condiciones de uso. La reorganización no relicencia materiales ni incorpora automáticamente paquetes privados.

**Archivo histórico:** [legacy/semantic-prototype](https://github.com/sgarcia87/IA_m/tree/legacy/semantic-prototype). El código, los documentos fundacionales, las imágenes y el README anteriores permanecen en esa rama y en el historial Git.
