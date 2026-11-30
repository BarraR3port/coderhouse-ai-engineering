# Almacenamiento de objetos en Nimbus

## Buckets

Nimbus Storage guarda archivos en buckets compatibles con la API de S3. Cada bucket pertenece a un equipo y se nombra con el formato `<equipo>-<propósito>-<entorno>`, por ejemplo `pagos-comprobantes-prod`. Los buckets son privados por defecto; hacer público un bucket requiere la aprobación del equipo de seguridad.

## URLs firmadas

Para que un cliente descargue o suba un archivo sin credenciales, el servicio genera una URL firmada. Las URLs de descarga vencen como máximo a los 15 minutos y las de subida a los 5 minutos. Una URL firmada vencida devuelve el error `403 SignatureExpired`, y el cliente debe pedir una nueva al servicio.

## Ciclo de vida

Cada bucket define reglas de ciclo de vida en el archivo `storage.yaml`. La regla por defecto mueve los objetos a la clase de almacenamiento frío a los 30 días y los elimina a los 365 días. Los buckets de comprobantes fiscales son la excepción: se conservan 10 años por requisitos legales y tienen el borrado bloqueado.

## Versionado y límites

El versionado de objetos está activado en todos los buckets de producción, de modo que sobrescribir o borrar un archivo deja disponible la versión anterior durante 30 días. Un objeto puede pesar hasta 5 TB, pero los archivos de más de 100 MB deben subirse con carga multiparte para tolerar cortes de red.
