# Caché distribuida en Nimbus

## Nimbus Cache

Nimbus Cache es un clúster de Redis 7 gestionado y compartido por todos los servicios. Cada servicio tiene su propio prefijo de claves con el formato `<servicio>:<entidad>:<id>`, por ejemplo `pagos:factura:9812`. Usar claves sin prefijo está bloqueado por una regla del proxy de Redis.

## Tiempo de vida (TTL)

Toda clave debe tener un TTL; el máximo permitido es de 24 horas. Los valores por defecto recomendados son 5 minutos para datos que cambian seguido, como el saldo de una cuenta, y 1 hora para catálogos o configuración. Una clave sin TTL dispara la alerta `CACHE-NO-TTL` en el siguiente escaneo nocturno.

## Invalidación

La estrategia estándar es cache-aside: el servicio lee de la caché, y si no encuentra el dato lo busca en la base de datos y lo guarda. Al modificar una entidad, el servicio borra la clave en lugar de actualizarla, para evitar que dos escrituras concurrentes dejen un valor viejo. Para invalidar muchas claves juntas se usa el comando `nimbus cache purge <prefijo>`.

## Memoria y desalojo

El clúster tiene 32 GB de memoria y la política de desalojo es `allkeys-lru`: cuando se llena, Redis elimina las claves menos usadas. Por eso la caché nunca debe ser la única copia de un dato. Si el uso de memoria supera el 85 % durante 15 minutos, se avisa al equipo de plataforma para ampliar el clúster.
