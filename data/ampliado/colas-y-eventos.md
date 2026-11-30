# Colas y eventos en Nimbus

## Nimbus Queue

Nimbus Queue es el servicio de colas de mensajes de la plataforma. Cada cola se declara en el archivo `queues.yaml` del servicio dueño y se crea en el despliegue. Un mensaje puede pesar hasta 256 KB; para datos más grandes se sube el contenido al almacenamiento de objetos y el mensaje lleva solo la referencia.

## Reintentos y cola de mensajes muertos

Si un consumidor falla al procesar un mensaje, Nimbus Queue lo reintenta hasta 5 veces con espera exponencial: 10 segundos, 30 segundos, 2 minutos, 10 minutos y 1 hora. Después del quinto fallo, el mensaje pasa a la cola de mensajes muertos (DLQ) con el sufijo `.dlq`. Los mensajes en una DLQ se conservan 7 días y se pueden reinyectar con `nimbus queue redrive <cola>`.

## Idempotencia

La entrega es "al menos una vez": un mismo mensaje puede llegar dos veces. Por eso todo consumidor debe ser idempotente. La convención es que cada mensaje lleve el encabezado `idempotency-key` y que el consumidor registre las claves procesadas durante 24 horas antes de aplicar efectos.

## Orden y colas FIFO

Las colas estándar no garantizan orden. Cuando el orden importa, por ejemplo en los movimientos de una misma cuenta, se usa una cola FIFO declarando `fifo: true` y un `group_id` por entidad. Las colas FIFO procesan como máximo 300 mensajes por segundo por grupo, así que no se usan para eventos de alto volumen como métricas o clics.
