# Bases de datos gestionadas en Nimbus

## Motor y planes

Nimbus DB es el servicio de PostgreSQL gestionado de la plataforma. Todas las instancias corren PostgreSQL 16 y se crean con el comando `nimbus db create <nombre> --plan <plan>`. Hay tres planes: `db-small` (2 vCPU, 4 GB de RAM), `db-medium` (4 vCPU, 16 GB) y `db-large` (16 vCPU, 64 GB). Cambiar de plan reinicia la instancia y produce un corte de entre 30 y 90 segundos, por eso se programa fuera de las ventanas de mayor tráfico.

## Backups y recuperación

Cada instancia tiene un backup completo diario a las 03:00 UTC y se guardan los últimos 14 días. Además, el registro de transacciones (WAL) se archiva cada 5 minutos, lo que permite la recuperación a un punto en el tiempo (PITR) con una pérdida máxima de 5 minutos de datos. La restauración nunca pisa la instancia original: `nimbus db restore <nombre> --to "2026-11-20T14:30:00Z"` crea una instancia nueva con el sufijo `-restore`.

## Réplicas de lectura

Los planes `db-medium` y `db-large` admiten hasta tres réplicas de lectura. La replicación es asíncrona y el retraso normal es menor a un segundo; si supera los 30 segundos, se dispara la alerta `DB-REPLICA-LAG`. Las consultas de reportes y analítica deben ir siempre a una réplica, nunca a la instancia primaria.

## Conexiones

Cada servicio se conecta a través de PgBouncer en modo transacción, con un máximo de 50 conexiones por servicio. Abrir conexiones directas a la base de datos primaria está prohibido, salvo para las migraciones, que corren con el usuario `migrator` y un tiempo máximo de bloqueo (`lock_timeout`) de 5 segundos.
