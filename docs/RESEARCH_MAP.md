# Mapa de investigación y migración

Actualizado el 6 de diciembre de 2026. Este documento evita duplicar manuscritos, motores y resultados entre repositorios.

## Reparto de responsabilidades

| Repositorio | Responsabilidad y estado |
|---|---|
| IA_m | Proyecto central. Arquitectura, dirección, referencias, evaluación y trazabilidad. |
| [iam-certified-reasoning](https://github.com/sgarcia87/iam-certified-reasoning) | Código y benchmarks de razonamiento verificable. Primer componente M12 ejecutable. |
| [padic-theta-observability](https://github.com/sgarcia87/padic-theta-observability) | Manuscrito theta, verificadores, resultados, auditorías y bibliografía. Canonical desde v0.1.6. |
| [observa-lab](https://github.com/sgarcia87/observa-lab) | Auditoría experimental, identificabilidad e incertidumbre. Informe inicial; software privado y datos de terceros no publicados. |
| [elliptic-fourier-duality](https://github.com/sgarcia87/elliptic-fourier-duality) | Fourier y obstrucciones a levantamientos; preserva las versiones citadas de theta. |
| [relational-geometry-observability](https://github.com/sgarcia87/relational-geometry-observability) | Investigación matemática de observadores, equivalencia, momentos y reconstrucción. |
| [modular-homometry](https://github.com/sgarcia87/modular-homometry) | Familias de indistinguibilidad modular. |
| [cosmological-homometry](https://github.com/sgarcia87/cosmological-homometry) | Línea independiente de modelos inversos relacionados; no inferir por ello una teoría física validada. |
| [musical-reconstruction-ambiguity](https://github.com/sgarcia87/musical-reconstruction-ambiguity) | Reconstrucción musical mediante fragmentos. |
| [Structural-Coherence-Audit](https://github.com/sgarcia87/Structural-Coherence-Audit) y [Semantic-Diffraction-in-Conceptual-Graphs](https://github.com/sgarcia87/Semantic-Diffraction-in-Conceptual-Graphs) | Estudios relacionados de grafos y semántica; no son el motor certificado. |

Otros repositorios especializados de geometría, Q12, tríadas y cubos conservan su independencia. No se han reorganizado ni revalidado en este cambio. No es necesario crear un repositorio por cada fase.

## Inventario funcional

| Módulos | Función principal | Estado |
|---|---|---|
| M1–M3 | Certificados algebraicos, procedencia, restricciones y levantamientos modulares | Archivos de investigación privados, integración pendiente |
| M4–M6 | Elección de observaciones, errores acotados, fallos compartidos y fiabilidad/calibración | Archivos de investigación privados, integración pendiente |
| M7–M8 | Reconstrucción homométrica, estudios theta y certificados de primalidad | Parte matemática theta publicada aparte; motor pendiente |
| M9–M10 | Momentos condicionados, leyes conjuntas, cotas exactas y diseño de observaciones | Archivos de investigación privados, integración pendiente |
| M11 | Aprendizaje del orden de consultas a partir de certificación | Archivos de investigación privados, integración pendiente |
| M12 | Formalización controlada y certificados vinculados al enunciado | Componente inicial publicado, no integración de todos los módulos |

No debe importarse todo el código de los paquetes de manera indiscriminada. Primero inventariar fuentes, dependencias, licencias, formatos, pruebas y resultados negativos; después extraer componentes independientes y comprobar compatibilidad de interfaces. Evitar resultados repetidos, claves, modelos o datos de terceros sin autorización.

## Migración verificada

| Destino | Versión inicial comprobada |
|---|---|
| Theta | [Migración v0.1.6](https://github.com/sgarcia87/padic-theta-observability/tree/b01a35a062d8df8b60af1aa52ee6f5c267b7d11f): manuscritos, 14 archivos de origen conservados íntegramente (incluido el aviso de derechos), verificadores y manifiesto de 19 entradas. |
| Motor certificado | [Componente M12](https://github.com/sgarcia87/iam-certified-reasoning/tree/a455f3bac5e0f78b7e30aa550d244b393c8915b1): motor y lector originales, gramática histórica extraída, test_core.py con 2.000 comprobaciones aritméticas y controles de procedencia, dos notas públicas de IA_m. |
| ObservaLab | [Informe inicial](https://github.com/sgarcia87/observa-lab/tree/8df7c9f0b3db8b4d54643cecb236e86b079ea480): piloto de grafito y procedencia, con limitaciones de reproducción sin los paquetes privados. |

Las tres antiguas rutas documentales en IA_m son referencias a sus nuevos destinos, no copias activas. Sus contenidos originales siguen en el historial y los destinos mantienen las notas copiadas byte a byte. El paquete theta preparado para Zenodo permanece como instantánea histórica; no se ha creado ni modificado un depósito o DOI en esta migración.

## Evidencia y límites

- [Benchmark theta](https://github.com/sgarcia87/iam-certified-reasoning/blob/a455f3bac5e0f78b7e30aa550d244b393c8915b1/docs/BENCHMARK_THETA.md): control exacto empatado, cobertura lingüística limitada.
- [Formalización M12](https://github.com/sgarcia87/iam-certified-reasoning/blob/a455f3bac5e0f78b7e30aa550d244b393c8915b1/docs/FORMALIZACION_M12.md): la política determinista precede a la propuesta neuronal; las pruebas sintéticas no prueban comprensión general.
- [Grafito medido](https://github.com/sgarcia87/observa-lab/blob/8df7c9f0b3db8b4d54643cecb236e86b079ea480/docs/OBSERVA_LAB_GRAFITO.md): comparación de modelos rivales dentro de cada curva. No hay identificación robusta ni servicio industrial validado.
- [Theta v0.1.6](https://github.com/sgarcia87/padic-theta-observability/blob/b01a35a062d8df8b60af1aa52ee6f5c267b7d11f/docs/THETA_CONSOLIDATED.md) y [estado de auditoría](https://github.com/sgarcia87/padic-theta-observability/blob/b01a35a062d8df8b60af1aa52ee6f5c267b7d11f/docs/THETA_AUDIT.md): revisión humana/formal completa y prioridad bibliográfica pendientes.
- [Observabilidad no lineal](https://github.com/sgarcia87/relational-geometry-observability/blob/cd85e19394fe6f5e553b399511b5e1fd9135f073/extensions/nonlinear-observability/README.md): distinción entre fibras de estados, observaciones agregadas y leyes conjuntas.

Las conclusiones físicas o filosóficas no se deducen automáticamente de los modelos matemáticos. Los resultados negativos y las abstenciones deben permanecer visibles.

## Próximos pasos

1. Integrar módulos por componentes en iam-certified-reasoning, con pruebas independientes y un contrato común de certificados, en lugar de duplicar paquetes.
2. Mantener el manuscrito theta y sus verificadores en padic-theta-observability, con revisión matemática y bibliográfica antes de reivindicar novedad.
3. Preparar una versión de ObservaLab ejecutable con datos explícitamente licenciados o instrucciones de acceso; separar evidencia científica de validación comercial.
4. Mantener IA_m como índice y arquitectura; enlazar versiones precisas, sin copiar de nuevo los informes de otras líneas.

La [rama histórica](https://github.com/sgarcia87/IA_m/tree/legacy/semantic-prototype) no debe recibir nuevas versiones del motor. El código original es un antecedente, no una dependencia del nuevo diseño.

## Política de actualización

Un avance publicado debe especificar qué cambió, qué modelo y alcance se utilizaron, qué control se aplicó, qué resultados se reprodujeron y qué sigue pendiente. Los manifiestos, metadatos de citación y referencias versionadas deben mantenerse coherentes cuando corresponda. No convertir una prueba finita en un teorema por acumulación de ensayos, ni una auditoría asistida por IA en arbitraje humano.
