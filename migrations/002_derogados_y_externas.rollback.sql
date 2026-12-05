-- Deshace 002. Borra primero las aristas hacia normas externas y esas normas.
DELETE FROM referencias
    WHERE destino_ordenamiento IN (SELECT clave FROM ordenamientos WHERE nivel = 'externa');
DELETE FROM ordenamientos WHERE nivel = 'externa';

ALTER TABLE chunks
    DROP CONSTRAINT chunks_nivel_check,
    DROP CONSTRAINT chunks_parte_check,
    DROP COLUMN total_partes,
    DROP COLUMN derogado;

ALTER TABLE ordenamientos
    DROP CONSTRAINT ordenamientos_publicacion_check,
    DROP CONSTRAINT ordenamientos_reglamenta_check,
    DROP CONSTRAINT ordenamientos_nivel_check,
    ALTER COLUMN publicacion_dof SET NOT NULL,
    ADD CONSTRAINT ordenamientos_nivel_check CHECK (nivel IN ('ley', 'reglamento', 'rmf')),
    ADD CONSTRAINT ordenamientos_check CHECK ((nivel = 'ley') = (reglamenta_a IS NULL));
