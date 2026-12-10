# Protocolo de anotación RGB–T 0.2

El piloto toma como referencia las etiquetas de los videos 2, 3, 4, 5, 8 y 10 de RGBT-3M. Usa cajas horizontales sobre la rejilla RGB, con origen arriba a la izquierda. El formato final es YOLO con clases 0 humo, 1 fuego y 2 persona. Para dibujar se usan las esquinas normalizadas en [0,1] y se convierten a centro, ancho y alto al exportar.

## Fuego

La clase `fire` (ID 1) representa **combustión activa**, con o sin llama visible. Usa una caja ajustada sobre la región activa observada o corroborada. Excluye terreno calentado por el sol, calor residual, superficies calientes sin combustión, reflejos, luces y humo por sí solo.

| Evidencia | Criterio |
|---|---|
| Llama visible | La forma o evolución de la llama y su base identifica combustión. |
| Foco térmico | La térmica aporta la señal principal. Corrobora la combustión con el registro RGB–T y evidencia de la escena o de su evolución. |
| Microfoco | Combustión corroborada en pocos píxeles. Conserva la caja ajustada en la rejilla original. |
| Combustión oculta | Humo o vegetación ocultan parte de un foco activo que puede localizarse por evidencias convergentes. Excluye regiones ocultas cuya extensión no puede justificarse. |
| Brasa activa | Hay evidencia de que el material sigue combustionando, por ejemplo reactivación o propagación en el combustible. El brillo persistente por sí solo también puede ser calor residual. |
| Indeterminado | La evidencia disponible resulta insuficiente. Conserva la caja como región ambigua para la supervisión parcial de fuego. |

Agrupa únicamente cuando exista evidencia de un frente común, por ejemplo continuidad visible en el combustible o evolución temporal coherente que vincula los focos. Registra qué evidencia viste. Separa focos independientes, incluso si las cajas se solapan. La proximidad, el solapamiento y la conectividad en una sola máscara sirven para proponer, y requieren corroboración para agrupar.

En **IGNITE**, aplica inicialmente la máscara térmica suministrada de ≥80 °C como evidencia auxiliar y revisa sus componentes de ocho vecinos. El área mínima y el umbral de consulta se pueden ajustar. A otros umbrales se usa el TIFF radiométrico alineado y su calibración. Compara área, temperatura máxima, RGB, térmica y vecinos disponibles. Una región mayor de 80 °C no basta para confirmar fuego. Una máscara vacía no certifica ausencia. En **FLAME2-DT** y **RGBT-3M**, la paleta y el canal monocromático aportan intensidad relativa, con revisión del registro y de la evolución cuando esté disponible. En **D-Fire** usa señales RGB que permitan corroborar combustión, sin inferir evidencia térmica; si el humo, la oclusión o un punto brillante dejan dudas sobre fuego, conserva el estado desconocido.

## Humo

- **Qué anotar.** Un penacho de combustión identificable en RGB. Puede ser blanco, gris u oscuro, denso o tenue. Usa el origen visible, la dirección de dispersión y los fotogramas vecinos para separar humo de nube, niebla, polvo y vapor. La visibilidad en IR es evidencia auxiliar.
- **Dónde poner el borde.** Desde la base visible hasta el último tramo continuo que se distingue del fondo en la imagen. Excluye el halo que solo se vuelve aparente al forzar contraste y el área detrás de una oclusión sin continuidad reconocible. Si parte del penacho sale de la imagen, fija la caja en el borde visible. Revisa al 100 % o con acercamiento antes de resolver un límite tenue.
- **Cuándo separar.** Usa una caja para el penacho continuo de una fuente. Si dos plumas permanecen visualmente distinguibles, anótalas por separado aunque sus cajas se solapen. Cuando se mezclen sin límite reproducible, conserva una envolvente visible y documenta el caso. El solapamiento con fuego o persona es normal.
- **Casos difíciles.** Registra denso, tenue, difuso o parcialmente visible según el rasgo dominante. Añade en notas el color y las condiciones de iluminación, viento o vegetación. Si la identidad o el borde sigue siendo indeterminado, conserva el fotograma como ambiguo.

## Personas

- Una caja por persona real, con cabeza, torso y extremidades hasta donde sean visibles. Excluye sombra, equipo separado, maniquíes, dibujos, reflejos y anuncios.
- Si hay una oclusión, encierra la porción visible si se reconoce a la persona. Marca oclusión parcial también para cortes del marco. Separa a personas cercanas si se distinguen, aunque sus cajas se crucen.
- Si solo hay una señal puntual o silueta dudosa, revisa RGB a tamaño completo y fotogramas vecinos. Conserva el caso como ambiguo si falta evidencia. Recorre toda la imagen incluso cuando el detector automático no sugiera personas.

## Verificación de imagen y registro

1. Primero observa RGB y la térmica original. En IGNITE puedes activar la máscara ≥80 °C. En FLAME2-DT compara también el PNG recuperado. Revisa estructuras próximas al objeto y en dos zonas separadas. El error importa cuando es comparable al tamaño del objeto pequeño. Marca desalineación si impide la correspondencia y deja el par fuera de la versión RGB–T hasta corregirlo en una derivada. Mientras el registro esté pendiente, cada panel muestra sus propias cajas. La previsualización explícita de la proyección en Avanzado sirve para comparar posiciones y no valida el registro.
2. Revisa cada clase por separado. Usa revisión exhaustiva para una clase cubierta por completo, ausencia confirmada solo tras revisar la imagen, positivos confirmados cuando las cajas sean confiables pero la cobertura sea parcial, y desconocida cuando falte evidencia. Conserva una revisión parcial si alguna clase o región queda abierta. Una imagen de fondo exhaustiva requiere ausencia confirmada de las tres clases.
3. Traza la caja en RGB o en un panel térmico con el registro comprobado. El visor usa la rejilla RGB original para guardar todas las cajas. Si desplazas, agrupas o divides una caja, conserva los IDs de las fuentes involucradas. El verificador exige geometría válida y excluye duplicados exactos.
4. En revisión ciega, traza las cajas antes de ver las originales o propuestas, idealmente con un segundo revisor. Conserva una revisión independiente por imagen y adjudica los desacuerdos de clase, objetos omitidos y límites antes de medir calidad.
5. Para el control de etiquetas originales, marca compatibilidad solo si el TXT original RGB cubre las tres clases y las instancias necesarias. Una imagen con persona añadida o fuego confirmado que faltaba se excluye de esa cohorte. Las máscaras de IGNITE quedan fuera del control.

## Ejemplos locales

Las láminas son recortes de trabajo de este piloto. Cada caso orienta la revisión y conserva los originales.

| Caso | Interpretación | Vista |
|---|---|---|
| RGBT-3M video3_frame_02199 | Penacho reconocible en RGB, focos anotados compactos y región cálida más amplia. Evitar extender el fuego a toda la zona brillante. | [RGB/T y cajas](examples/rgbt3m_04.jpg) |
| RGBT-3M video5_frame_00164 | Tres focos separados con sus cajas pequeñas. Agrupar exige evidencia de continuidad. | [RGB/T y cajas](examples/rgbt3m_07.jpg) |
| RGBT-3M video2_frame_01197 | Penacho cortado arriba. Terminar la caja en el borde visible. | [RGB/T y cajas](examples/rgbt3m_02.jpg) |
| RGBT-3M video5_frame_01797 y 01804 | Dos personas cortadas por el borde inferior aparecen sin caja en la primera imagen y anotadas individualmente en la segunda. La referencia contiene omisiones. | [Primer caso](examples/rgbt3m_06.jpg) · [Segundo caso](examples/rgbt3m_07.jpg) |
| FLAME2-DT 7_frame_0009 | El detector recupera dos personas y deja una tercera visible. Varios rectángulos IR cubren terreno sin llama discernible. Revisar las relaciones RGB–IR antes de unir cajas. | [Vista](examples/flame2_dt_03.jpg) |
| IGNITE 0003_000019_20260226_033942 | Hay velo visible sobre el paisaje y la máscara no genera cajas. Decidir identidad del humo con continuidad temporal y revisar las demás clases. | [Vista](examples/ignite_02.jpg) |
| D-Fire PublicDataset01330 | Una persona impresa sobre un autobús provocó una propuesta de alta puntuación. Excluirla de la clase persona. | [Candidatos de persona](person_candidate_review.csv) |

La revisión semántica 0.2 conserva los identificadores YOLO y la identidad del piloto. Los borradores y verificaciones anteriores siguen siendo legibles con su evidencia original. Las notas de fotos y el análisis de cajas ayudan a reproducir significado y geometría. Las distribuciones de áreas de la referencia sirven para diagnosticar diferencias y estratificar el muestreo.
