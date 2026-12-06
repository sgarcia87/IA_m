# IA_m — arquitectura de investigación

**Estado: primera integración ejecutable, 6 de diciembre de 2026.** Esta página establece el contrato conceptual. La [versión v0.2.0](https://github.com/sgarcia87/iam-certified-reasoning/tree/c3bc05f29c0c85b6b23ac62948a1f5216490d455/integration) integra las capacidades principales de M1–M12 mediante consultas estructuradas, backends aislados y registros verificables. No realiza todavía composición autónoma general de las operaciones ni comprensión libre certificada. El [motor ObservaLab](https://github.com/sgarcia87/observa-lab/tree/88747d81ca398ab51e519b207d9b3b6b622fa8e7/engine) comparte el principio de separar cálculo, modelo y alcance de la evidencia.

## 1. Separar realidad admisible, observación y conclusión

Sea X un conjunto explícito de estados admisibles, O una familia de operadores de observación, y g una propiedad de interés. Para un informe y, con el modelo de errores fijado, definimos

    C(y) = {x en X : x es compatible con y}
    A(y) = {g(x) : x en C(y)}.

Si C(y) es vacío, la evidencia y el modelo son incompatibles. Si A(y) tiene un único elemento, la propiedad está determinada. Si contiene varios valores, hay ambigüedad: el sistema debe conservarla y, si puede, producir testigos compatibles de respuestas diferentes. Si no puede calcular el conjunto o un certificado válido, debe distinguir ese límite computacional de la falta matemática de identificación.

En problemas de distribuciones, X puede ser un espacio de leyes de probabilidad en lugar de estados puntuales. Los histogramas marginales no equivalen a su distribución conjunta. Ante fallos compartidos, el conjunto compatible puede ser una unión de componentes disjuntas; reducirlo automáticamente a un solo intervalo puede perder información.

## 2. Flujo de trabajo propuesto

La [extensión ejecutable v0.2.1](https://github.com/sgarcia87/iam-certified-reasoning/blob/22bc806972d387548ba0d95b33424ae70cb2c050/integration/tests/scalable_observation/README.md) realiza un primer ciclo concreto de planificación, incorporación de informes exactos y recertificación en espacios afines sobre cuerpos primos. Es una composición limitada al dominio de M1; las restantes etapas de aprendizaje y traducción no se integran automáticamente en ese ciclo.

    Enunciado / datos y procedencia
              |
    Formalización controlada o propuesta pendiente
              |
    Hipótesis + dominio + modelo de observación y error
              |
    Motor de cálculo y construcción de testigos
              |
    Verificador independiente del certificado
              |
    Conclusión / alternativas / abstención
              |
    Diseño de la próxima observación
              |
    Aprendizaje y revisión de hipótesis

No toda tarea necesita todos los pasos. El cálculo exacto y el motor de interpretación deben permanecer separados. Una traducción propuesta por un modelo de lenguaje se confirma por un procedimiento independiente o se presenta como una conclusión condicional; no se certifica automáticamente un significado desconocido.

La [extensión v0.2.2](https://github.com/sgarcia87/iam-certified-reasoning/blob/3d75fb8b04f92706e8f293bfd3d45bf45d8dd83c/integration/tests/sympy_comparison/README.md) separa el cálculo reutilizable de premisas, las conclusiones y sus verificaciones individuales. Las propuestas externas de factores y de siguiente primo tampoco son evidencia por sí solas: M8 exige pruebas aritméticas y los testigos de todos los enteros intermedios. Estas son interfaces concretas, no un orquestador autónomo general.

La [extensión v0.2.3](https://github.com/sgarcia87/iam-certified-reasoning/blob/1567ace5e56d000507d70d652e83463e00ec4deb/integration/tests/robust_observation/README.md) añade planificación fija y decodificación robusta de observaciones afines sobre cuerpos primos, con máscaras de fallo declaradas. Las sondas equivalentes algebraicamente solo se comprimen si también tienen la misma supervivencia ante los fallos permitidos. Los informes pueden identificar el objetivo aunque no identifiquen la fuente defectuosa. No se infiere automáticamente la topología de fallos ni se promete un óptimo adaptativo.

La [extensión v0.2.4](https://github.com/sgarcia87/iam-certified-reasoning/blob/8929bdf06d3d6cbb3155d6c4a5d51fe66be7495f/integration/tests/adaptive_repeats/README.md) verifica la independencia afín mediante direcciones de inversa por la derecha y una relación del objetivo. Para catálogos completos de réplicas y costes constantes por coordenada, utiliza el óptimo de coste inicial y distingue el presupuesto de errores individuales del de fuentes completas. Una fuente se excluye solo si su reporte contradice una coordenada ya certificada bajo el modelo. Los historiales fuera de esa política y los modelos no admitidos no se certifican con esta fórmula. La [extensión recursiva de M8](https://github.com/sgarcia87/iam-certified-reasoning/blob/8929bdf06d3d6cbb3155d6c4a5d51fe66be7495f/integration/tests/recursive_hints/README.md) trata todos los factores propuestos como evidencia pendiente de verificación, con SymPy opcional y el formato de prueba anterior intacto.

La [extensión v0.2.5](https://github.com/sgarcia87/iam-certified-reasoning/blob/f94dc48b472da3502fa351fba62dd63ca9a0c46e/integration/tests/adaptive_partial_sources/README.md) admite cobertura parcial de coordenadas independientes, con una lista explícita de fuentes por coordenada. Cada fuente demostrada defectuosa consume presupuesto global aunque no mida coordenadas posteriores. Si falta cobertura, un testigo de colisión excluye toda política garantizada en ese catálogo. Los ejemplos de formas mixtas se resuelven con el M6 finito ya existente y se contrastan con enumeración independiente, incluida una causa común que hace imposible determinar el objetivo. La fórmula cerrada no se aplica a esos catálogos generales.

## 3. Contratos que deben compartirse

| Componente | Responsabilidad | Garantía o límite |
|---|---|---|
| Formalización | Operadores, variables, hipótesis, objetivo y vínculo con el texto fuente | Una propuesta fuera de la gramática no equivale a comprensión certificada. |
| Modelo de evidencia | Mediciones, dependencias, precisión y errores admisibles | La garantía es condicional al modelo, no una prueba de su fidelidad al mundo. |
| Solucionador | Construcción de conclusiones, cotas o alternativas | Una heurística puede proponer; no debe presentar como probado lo no certificado. |
| Verificador | Comprobar el cálculo, sus testigos y sus premisas formales | La verificación aritmética no certifica por sí sola el significado de una frase. |
| Planificador | Elegir mediciones disponibles según coste y capacidad de identificación | Distinguir óptimo fijo, adaptativo, esperado y de peor caso. |
| Aprendizaje | Estimar fiabilidad y proponer nuevas hipótesis o reglas | Cambiar la estrategia no cambia automáticamente el criterio de prueba. |
| Representación | Proponer transformaciones y comprobar qué conservan | No afirmar que toda geometría reduzca complejidad. |

Los formatos de salida deben incluir la versión, el identificador de las premisas, la procedencia, el método y el estado del certificado. Un hash permite comprobar integridad y vinculación, no demuestra autenticidad ni equivalencia semántica.

## 4. Niveles de aprendizaje

El orden adaptativo de consultas cuenta con pruebas sintéticas en los prototipos de M11. El descubrimiento de dependencias entre fuentes, la adquisición de reglas de formalización nuevas y la revisión autónoma de relaciones son objetivos posteriores. No se han demostrado como un aprendizaje autónomo general.

Las nuevas reglas requieren datos de referencia fiables, pruebas positivas y negativas, comparación con una versión congelada y un procedimiento de retirada ante contraejemplos. No debe confundirse concordancia entre dos modelos de lenguaje con verificación independiente.

## 5. Evaluación y criterio de publicación

La integración progresiva en [iam-certified-reasoning](https://github.com/sgarcia87/iam-certified-reasoning) debe mantener solucionadores y verificadores separados, casos congelados y controles exactos convencionales. Un resultado negativo es parte de la investigación. Para una afirmación de superioridad, comparar algoritmos con los mismos datos, hipótesis, herramientas y presupuesto.

El piloto theta es una demostración de aplicación de reglas, no una prueba de teoremas universales por IA_m. El piloto de grafito es una comparación experimental bajo modelos empíricos, no una identificación de la estructura. Los resultados matemáticos completos y la validación experimental deben vivir en sus repositorios especializados.

## 6. Relación con la investigación original

La dualidad, el equilibrio, la síntesis y la representación geométrica motivaron la exploración de relaciones y observadores. Su valor científico se evalúa mediante problemas formales, comparación con alternativas y evidencia reproducible. Una analogía con la percepción o la consciencia no se toma como demostración de una propiedad física o cognitiva.

El [archivo histórico](LEGACY.md) conserva la implementación inicial. El [mapa de investigación](RESEARCH_MAP.md) delimita los componentes vigentes y el plan de migración.
