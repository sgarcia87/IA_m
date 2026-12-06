# Mapa de investigación y migración

Actualizado el 6 de diciembre de 2026. Este documento evita duplicar manuscritos, motores y resultados entre repositorios. La reorganización de IA_m es documental; la creación y población de los nuevos repositorios sigue pendiente.

## Reparto de responsabilidades

| Repositorio | Responsabilidad y estado |
|---|---|
| IA_m | Proyecto central. Arquitectura de investigación, dirección, referencias, evaluación y trazabilidad. |
| iam-certified-reasoning (previsto) | Código, formatos de certificados, integraciones y benchmarks de razonamiento verificable. |
| padic-theta-observability (previsto) | Manuscrito theta, verificadores aritméticos, resultados, auditorías y bibliografía. |
| observa-lab (previsto) | Casos de auditoría experimental, modelos rivales, procedimientos de incertidumbre y diseño de medición. Separar investigación de producto. |
| [elliptic-fourier-duality](https://github.com/sgarcia87/elliptic-fourier-duality) | Mantener dualidad de Fourier y obstrucciones a levantamientos; preservar las versiones citadas de theta y enlazar su futura ubicación. |
| [relational-geometry-observability](https://github.com/sgarcia87/relational-geometry-observability) | Investigación matemática de observadores, equivalencia, momentos y reconstrucción. |
| [modular-homometry](https://github.com/sgarcia87/modular-homometry) | Familias de indistinguibilidad modular. |
| [cosmological-homometry](https://github.com/sgarcia87/cosmological-homometry) | Línea independiente de modelos inversos relacionados; no inferir por ello una teoría física validada. |
| [musical-reconstruction-ambiguity](https://github.com/sgarcia87/musical-reconstruction-ambiguity) | Reconstrucción musical mediante fragmentos. |
| [Structural-Coherence-Audit](https://github.com/sgarcia87/Structural-Coherence-Audit) y [Semantic-Diffraction-in-Conceptual-Graphs](https://github.com/sgarcia87/Semantic-Diffraction-in-Conceptual-Graphs) | Estudios relacionados de grafos y semántica; no son el motor certificado. |

Otros repositorios especializados de geometría, Q12, tríadas y cubos conservan su independencia. No se han reorganizado ni revalidado en este cambio. No es necesario crear un repositorio por cada fase.

## Inventario funcional de los prototipos privados

Este índice organiza el trabajo documentado; no afirma que los módulos estén integrados o publicados en esta rama.

| Módulos | Función principal |
|---|---|
| M1–M3 | Certificados algebraicos, procedencia y alcance, restricciones y levantamientos modulares. |
| M4–M6 | Elección de observaciones, errores acotados, fallos compartidos y fiabilidad/calibración. |
| M7–M8 | Reconstrucción homométrica, estudios theta y certificados de primalidad. Las demostraciones theta pertenecen a la línea matemática especializada. |
| M9–M10 | Momentos condicionados, leyes conjuntas, cotas exactas y diseño de observaciones. |
| M11 | Aprendizaje del orden de consultas a partir de resultados de certificación. |
| M12 | Formalización controlada, verificación de operadores y premisas, certificados vinculados al enunciado. |

No debe importarse todo el código de los paquetes de manera indiscriminada. Primero inventariar fuentes, dependencias, licencias, formatos, pruebas y resultados negativos; después extraer componentes independientes y comprobar compatibilidad de interfaces. Evitar incorporar archivos de resultados repetidos, claves, modelos de terceros sin autorización o datos de terceros sin revisar sus condiciones.

## Evidencia y límites de las líneas activas

- [Benchmark theta](BENCHMARK_THETA.md): comparación controlada con un control exacto y modelos pequeños. El motor empata con el control exacto y queda fuera de alcance en las ocho reformulaciones.
- [Formalización M12](FORMALIZACION_M12.md): la política determinista debe preceder a la propuesta neuronal; las nuevas pruebas son sintéticas y no prueban comprensión general.
- [Grafito medido](OBSERVA_LAB_GRAFITO.md): dos muestras, modelos rivales dentro de cada curva y ventanas reservadas. Conclusión no robusta; no se ha validado un servicio industrial.
- [Theta v0.1.6, versión citada](https://github.com/sgarcia87/elliptic-fourier-duality/blob/95ceffd9d285579391e541f1b4b3bd7989c54477/docs/THETA_CONSOLIDATED.md): clasificación de grados y soportes mínimos, coordenada óptima, precisión y reparación del fallo tardío. [Estado de auditoría](https://github.com/sgarcia87/elliptic-fourier-duality/blob/95ceffd9d285579391e541f1b4b3bd7989c54477/docs/THETA_AUDIT.md). Falta revisión humana o formal completa y establecer prioridad bibliográfica.
- [Observabilidad no lineal](https://github.com/sgarcia87/relational-geometry-observability/blob/cd85e19394fe6f5e553b399511b5e1fd9135f073/extensions/nonlinear-observability/README.md): distinción entre fibras de estados, observaciones agregadas y leyes conjuntas.

Las conclusiones físicas o filosóficas no se deducen automáticamente de los modelos matemáticos. Los resultados negativos y las abstenciones deben permanecer visibles al migrar.

## Plan de migración

1. Crear los tres repositorios previstos y verificar sus permisos, ramas y condiciones de uso.
2. Transferir theta desde su versión consolidada actual, con verificadores, manifiesto, citación, licencias y referencias a los commits originales; comprobar la reproducción antes de cambiar el enlace principal. No borrar las versiones citadas.
3. Preparar el motor certificado por componentes, con entorno reproducible, ejemplos mínimos y pruebas; no presentar M1–M12 como una instalación funcional hasta comprobar sus interfaces y dependencias.
4. Trasladar el piloto de grafito y sus procedimientos a ObservaLab, conservando las referencias a los datos originales y sin redistribuir datos de terceros sin autorización. Mantener el estudio experimental separado de cualquier afirmación comercial.
5. Sustituir en IA_m las notas de las líneas especializadas por índices o referencias versionadas una vez verificadas sus copias de destino. Hasta entonces se conservan las tres rutas actuales, sin crear enlaces a repositorios que todavía no existen.

La [rama histórica](https://github.com/sgarcia87/IA_m/tree/legacy/semantic-prototype) no debe recibir nuevas versiones del motor. El código original es un antecedente, no una dependencia del nuevo diseño.

## Política de actualización

Un avance publicado debe especificar qué cambió, qué modelo y alcance se utilizaron, qué control se aplicó, qué resultados se reprodujeron y qué sigue pendiente. Los manifiestos, metadatos de citación y referencias versionadas deben mantenerse coherentes cuando corresponda. No convertir una prueba finita en un teorema por acumulación de ensayos, ni una auditoría asistida por IA en arbitraje humano.
