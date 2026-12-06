# ObservaLab — piloto de auditoría de identificabilidad sobre grafito medido

6 de diciembre de 2026. Dirección de investigación: Sergi Garcia Mecinas; ensayos de Dot y auditoría adicional de ChatGPT. Estudio de desarrollo separado de los resultados matemáticos de IA_m. No constituye una validación industrial ni una certificación de estructura.

## Pregunta y datos

¿Una mejora predictiva al añadir una contribución empírica de pares AB a un perfil turbostrático T permite distinguir físicamente las estructuras? Se comparan T y T+AB dentro de cada difractograma; no se comparan directamente intensidades de muestras diferentes.

Fuentes:
- Pascal Puech et al., [Addressing the effect of stacking faults in X-ray diffractograms of graphite through atom-scale simulations](https://doi.org/10.1016/j.cartre.2023.100311), [repositorio numérico](https://github.com/PascalPuech/X_Ray), ejemplo interface_Xray/2000.txt. No se verificó la identidad de la muestra o su tratamiento exacto.
- Adriana Jiménez-Vázquez, [X-ray diffraction patterns of mineral phases](https://doi.org/10.5281/zenodo.20032690), Graphite.dat, CC BY 4.0.

Se utilizan perfiles empíricos inspirados en el paquete de Puech, no un refinamiento físico completo ni una reproducción integral del ajuste MATLAB. Los modelos ajustan sus propios parámetros de escala, desplazamiento y fondo; T+AB añade un peso. La comparación usa ventanas contiguas reservadas antes del ajuste.

## Resultado original de Dot

| Curva | Fondo | RMSE T, 43–46° | RMSE T+AB, 43–46° |
|---|---|---:|---:|
| Puech | Constante | 2142.95 | 224.32 |
| Puech | Lineal | 2172.38 | 1117.47 |
| Mineral | Constante | 38.81 | 36.56 |
| Mineral | Lineal | 42.89 | 41.47 |

La ventaja localizada de Puech no se conserva en 46–49°. Al reservar todo 39–49°, ambos perfiles son prácticamente indistinguibles y predicen mal. Una proyección sobre direcciones de fondo, pendiente, escala media y desplazamiento angular reduce alrededor del 98% de la separación entre las predicciones de Puech en 43–46°. Esta proyección geométrica no impone límites físicos a los ajustes, ni equivale a una probabilidad de diagnóstico.

## Auditoría adicional: calibración acotada

Se comparan las formas archivadas y se modifica solo el perfil T mediante

    A(a,s,b,c)=B+(1+a) S(s)+R(b+c z)
    |a|,|b|,|c|<=v; |s|<=h.

B es el fondo archivado, S(s) el perfil reevaluado con desplazamiento s, R el rango de intensidades medidas y z el ángulo centrado y normalizado. Se admite una pendiente adicional también para un fondo originalmente constante. Para cada s, una solución factible y una desigualdad dual del mínimo de cuadrados acotado dan cotas; una cota Lipschitz extiende la cota inferior de una malla de 201 desplazamientos al intervalo continuo. Se evalúan numéricamente en coma flotante, no con redondeo dirigido.

Porcentaje de separación RMS mínima respecto a la separación archivada en Puech:

| Tolerancia v | h | Fondo original constante | Fondo original lineal |
|---:|---:|---:|---:|
| 1% | 0.01° | 87.82–87.93% | 76.08–76.32% |
| 5% | 0.05° | 47.40–47.96% | 19.16–20.42% |
| 20% | 0.10° | 14.24–15.52% | 0–2.26% |
| 100% | 0.40° | 0–2.01% | 0–1.98% |

Las tolerancias son hipótesis exploratorias, no mediciones instrumentales. El control de 100% permite incluso anular la escala. Los intervalos se refieren a dos predicciones congeladas bajo esta familia de calibración; una cota inferior cero no demuestra coincidencia exacta. La conclusión del 98% debe leerse en función del presupuesto de calibración.

## Auditoría adicional: ventanas reservadas del mineral

Se hicieron 42 ajustes (siete ventanas, tres fondos, dos perfiles) y 33 ajustes a pesos AB prefijados. Los candidatos se eligen por error de entrenamiento, nunca por error reservado. Se conservan soluciones anteriores factibles después de detectar un mínimo local desfavorable en una primera ejecución. La búsqueda no lineal no está certificada globalmente.

RMSE agregado de las cinco ventanas disjuntas de 2° (39–49°):

| Fondo | T | T+AB |
|---|---:|---:|
| Constante | 23.241 | 24.151 |
| Lineal | 25.276 | 23.431 |
| Cuadrático | 25.136 | 23.594 |

El ganador depende del fondo y de la ventana. Para 43–46°, el peso AB ajustado cambia de 1 a 0.233 y 0.230 con los fondos constante, lineal y cuadrático. En una reserva más amplia, el fondo cuadrático permite amplitud cero y el peso deja de tener relevancia. No interpretar esos pesos como fracciones físicas de pares.

## Dictamen y evidencia pendiente

**No se ha identificado de manera robusta la estructura.** Hay una región candidata con ventaja predictiva, sensible a la calibración y a las hipótesis de fondo. Una auditoría debería conservar explicaciones alternativas, estimar qué separación persiste con límites instrumentales reales y solicitar réplicas, covarianza o incertidumbres, patrón de calibración y modelos físicos rivales de la misma muestra. No se ha medido una ventaja frente a herramientas convencionales ni una reducción de adquisiciones o errores de diagnóstico; no hay cliente de pago validado.

El paquete original ObservaLab_grafito_datos_medidos.zip tiene 12 entradas de manifiesto comprobadas y es idéntico al original conservado en la auditoría. Los veinte ajustes originales del mineral y los 75 ajustes adicionales se reprodujeron en la auditoría anterior, cuyos resultados se conservan en ObservaLab_auditoria_grafito_2026-12-06.zip. La descarga de 2000.txt completo falló; el control nuevo de Puech se limita a la ventana archivada. NumPy/SciPy y los mínimos numéricos pueden variar entre plataformas. No se publica aquí el código privado ni se redistribuyen los datos de terceros.

Esta página documenta una aplicación experimental relacionada con IA_m, sin modificar su código histórico ni desplegar un servicio comercial de ObservaLab.
