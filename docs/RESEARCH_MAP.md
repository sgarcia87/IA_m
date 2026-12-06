# Mapa de investigación y migración

Actualizado el 6 de diciembre de 2026. Este documento evita duplicar manuscritos, motores y resultados entre repositorios.

## Reparto de responsabilidades

| Repositorio | Responsabilidad y estado |
|---|---|
| IA_m | Proyecto central. Arquitectura, dirección, referencias, evaluación y trazabilidad. |
| [iam-certified-reasoning](https://github.com/sgarcia87/iam-certified-reasoning) | Código y benchmarks de razonamiento verificable. [Integración principal M1–M12 v0.2.0](https://github.com/sgarcia87/iam-certified-reasoning/tree/c3bc05f29c0c85b6b23ac62948a1f5216490d455/integration), consultas y certificados estructurados. |
| [padic-theta-observability](https://github.com/sgarcia87/padic-theta-observability) | Manuscrito theta, verificadores, resultados, auditorías y bibliografía. Canonical desde v0.1.6. |
| [observa-lab](https://github.com/sgarcia87/observa-lab) | Auditoría experimental, identificabilidad e incertidumbre. [Motor v0.1.0](https://github.com/sgarcia87/observa-lab/tree/88747d81ca398ab51e519b207d9b3b6b622fa8e7/engine) de ajuste, calibración y diseño de medición; datos de terceros excluidos. |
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

[Adaptación bajo cobertura parcial y catálogo mixto](https://github.com/sgarcia87/iam-certified-reasoning/blob/f94dc48b472da3502fa351fba62dd63ca9a0c46e/integration/tests/adaptive_partial_sources/README.md). El óptimo minimax cerrado de v0.2.4 no requiere un grafo completo: los conjuntos de fuentes pueden diferir, ser disjuntos o tener réplicas extra, si cada coordenada libre posee al menos 2t+1 fuentes y el presupuesto de fallos es global. La operación adicional comprueba esas hipótesis, entrega un contraejemplo para cobertura insuficiente desde el historial vacío y recertifica prefijos de la política. Se reproduce la nueva prueba de Dot (390.241 escenarios) y se comprueba por enumeración independiente un caso mixto sin direcciones triplicadas, utilizando M6 para resolver el minimax finito. Añadir una causa común puede destruir la identificabilidad completa. No se ha resuelto la caracterización general ni el ruido continuo; falta revisión externa y prioridad bibliográfica.

## Investigación abierta: frontera geométrica de fallos mixtos (6 de diciembre de 2026)

[Experimento y certificados](https://github.com/sgarcia87/iam-certified-reasoning/blob/b15ef149973c989306741798b85d04a0f353b609/research/mixed-source-geometry/README.md), rama de investigación de iam-certified-reasoning sobre la base v0.2.5. No es una nueva versión de integración. El piloto compara las 4.096 familias de fallo por catálogo, manteniendo las tres parejas internas de fuente y variando las doce parejas cruzadas; cada reporte admite errores dentro de una sola pareja permitida o sus subconjuntos, no fallos simultáneos de parejas distintas. En el testigo F₁₁, el mismo matroide uniforme de rango dos y la misma familia de fallos no determinan el óptimo adaptativo: cinco frente a seis consultas, con óptimo fijo seis en ambos. El informe enlazado documenta los algoritmos, controles y límites. No se deduce una ley general de la geometría ni una ventaja industrial.

Responsabilidad: el código y los certificados permanecen en iam-certified-reasoning; relational-geometry-observability registra la conexión matemática por referencia, e IA_m conserva el índice y el estado. ObservaLab permanece sin cambios: su incertidumbre instrumental continua requiere un modelo y validación propios. Pendientes: auditoría independiente por otro agente/humano, revisión bibliográfica y búsqueda de invariantes proyectivos o criterios más baratos que el minimax completo.

## Próximos pasos

1. Mantener la integración estable v0.2.5; investigar y auditar la frontera geométrica antes de cualquier migración, y avanzar hacia composición explícita entre dominios con pruebas independientes.
2. Mantener el manuscrito theta y sus verificadores en padic-theta-observability, con revisión matemática y bibliográfica antes de reivindicar novedad.
3. Validar ObservaLab v0.1.0 en nuevas mediciones con incertidumbre instrumental justificada y datos accesibles; separar evidencia científica de validación comercial.
4. Mantener IA_m como índice y arquitectura; enlazar versiones precisas, sin copiar de nuevo los informes de otras líneas.

La [rama histórica](https://github.com/sgarcia87/IA_m/tree/legacy/semantic-prototype) no debe recibir nuevas versiones del motor. El código original es un antecedente, no una dependencia del nuevo diseño.

## Política de actualización

Un avance publicado debe especificar qué cambió, qué modelo y alcance se utilizaron, qué control se aplicó, qué resultados se reprodujeron y qué sigue pendiente. Los manifiestos, metadatos de citación y referencias versionadas deben mantenerse coherentes cuando corresponda. No convertir una prueba finita en un teorema por acumulación de ensayos, ni una auditoría asistida por IA en arbitraje humano.
