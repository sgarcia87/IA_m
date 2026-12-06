# Archivo histórico de IA_m

**Estado conservado:** commit [ead32f620d3608ec505f9d1e40164d8ab12b68e6](https://github.com/sgarcia87/IA_m/tree/ead32f620d3608ec505f9d1e40164d8ab12b68e6).

La rama [legacy/semantic-prototype](https://github.com/sgarcia87/IA_m/tree/legacy/semantic-prototype) conserva exactamente ese árbol. Se creó antes de retirar los archivos heredados de main. No se ha reescrito el historial.

## Materiales conservados

| Archivo | Motivo de separación de la rama activa |
|---|---|
| [IA-m2.py](https://github.com/sgarcia87/IA_m/blob/ead32f620d3608ec505f9d1e40164d8ab12b68e6/IA-m2.py) | Implementación monolítica histórica: expansión semántica, embeddings, grafos, visualización y publicación FTP. Contiene funciones de versiones anteriores y funciones repetidas. No implementa el motor certificado actual. |
| [IA_m_v0.0.py](https://github.com/sgarcia87/IA_m/blob/ead32f620d3608ec505f9d1e40164d8ab12b68e6/IA_m_v0.0.py) | Primera generación de expansión y visualización semántica; carga servicios y modelos al inicializar. |
| [IA_Q.py](https://github.com/sgarcia87/IA_m/blob/ead32f620d3608ec505f9d1e40164d8ab12b68e6/IA_Q.py) | Ejemplo de cuadrado conceptual con emergencias predefinidas. No es un aprendizaje ni un cálculo general de síntesis. |
| [requeriments.txt](https://github.com/sgarcia87/IA_m/blob/ead32f620d3608ec505f9d1e40164d8ab12b68e6/requeriments.txt) | Dependencias del prototipo histórico; incluye una instrucción de descarga que no es un requisito válido de pip. |
| [La Realidad.pdf](https://github.com/sgarcia87/IA_m/blob/ead32f620d3608ec505f9d1e40164d8ab12b68e6/La%20Realidad.pdf) | Documento fundacional. Conservado como origen conceptual, no como certificación de las afirmaciones científicas actuales. |
| [A_Structural_Approach_to_Equilibrium_and (1).pdf](https://github.com/sgarcia87/IA_m/blob/ead32f620d3608ec505f9d1e40164d8ab12b68e6/A_Structural_Approach_to_Equilibrium_and%20%281%29.pdf) | Documento histórico conservado íntegro; no se emite aquí un nuevo dictamen sobre su contenido. |
| [baricentro.jpg](https://github.com/sgarcia87/IA_m/blob/ead32f620d3608ec505f9d1e40164d8ab12b68e6/baricentro.jpg), [cuadrado.jpg](https://github.com/sgarcia87/IA_m/blob/ead32f620d3608ec505f9d1e40164d8ab12b68e6/cuadrado.jpg) | Material visual de la etapa anterior. |

El [README original](https://github.com/sgarcia87/IA_m/blob/ead32f620d3608ec505f9d1e40164d8ab12b68e6/README.md) conserva la descripción previa de la expansión semántica, dualidades, equilibrio, síntesis y su inspiración geométrica.

## Alcance de la revisión

Se inspeccionó el árbol completo, el README, las licencias, las dependencias, la estructura de los tres scripts y las tres notas recientes. No se ejecutó el prototipo histórico, ni se hizo una nueva auditoría matemática de los PDF. La decisión de archivar se basa en la separación de responsabilidades del proyecto, no en declarar que todos los materiales históricos sean erróneos. Los archivos binarios se conservan por sus objetos Git originales.

Las tres notas recientes fueron trasladadas íntegramente a sus repositorios especializados; en main permanecen referencias a los destinos y los contenidos originales se conservan en el historial. Las licencias originales se conservan en ambas ramas. El historial y los enlaces a commits permiten recuperar los archivos.

Para consultar el estado antiguo se puede usar:

    git switch legacy/semantic-prototype

o abrir directamente la rama histórica en GitHub. Este comando selecciona el código antiguo; no es una instalación ni una recomendación de ejecutarlo sin revisar dependencias y configuración.
