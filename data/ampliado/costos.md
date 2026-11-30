# Costos y presupuesto de infraestructura en Nimbus

## Etiquetado de recursos

Todo recurso de la plataforma (instancias, bases de datos, buckets, colas) debe llevar las etiquetas `equipo`, `servicio` y `entorno`. Los recursos sin etiquetas se detectan en el escaneo semanal y, si siguen sin etiquetar 7 días después, se apagan automáticamente en los entornos que no son de producción.

## Presupuestos por equipo

Cada equipo tiene un presupuesto mensual de infraestructura aprobado por finanzas. Cuando el gasto proyectado del mes supera el 80 % del presupuesto, el líder del equipo recibe la alerta `BUDGET-80`; al superar el 100 %, el director de ingeniería debe aprobar cualquier recurso nuevo.

## Entornos efímeros

Los entornos de prueba que se crean para cada pull request se destruyen automáticamente 48 horas después de cerrarse el pull request o a los 7 días de inactividad, lo que ocurra primero. Para mantener uno vivo más tiempo se agrega la etiqueta `keep-alive` con una fecha de vencimiento, que no puede superar los 30 días.

## Reportes

El tablero de costos se actualiza todos los días a las 08:00 UTC y muestra el gasto por equipo, servicio y entorno. El primer lunes de cada mes, el equipo de plataforma publica el reporte de optimización con los recursos ociosos, por ejemplo instancias con uso de CPU menor al 5 % durante 14 días, y el ahorro estimado de apagarlos.
