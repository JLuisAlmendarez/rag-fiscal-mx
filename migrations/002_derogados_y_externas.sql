-- 002_derogados_y_externas: decisiones 4 y 8 de la ingesta.
-- depends: 001_init

-- Decisión 4: los artículos derogados se guardan, marcados. El agente puede
-- responder "ese artículo está derogado" en lugar de "no lo encontré".
ALTER TABLE chunks
    ADD COLUMN derogado boolean NOT NULL DEFAULT false,
    ADD COLUMN total_partes smallint NOT NULL DEFAULT 1 CHECK (total_partes >= 1),
    ADD CONSTRAINT chunks_parte_check CHECK (parte >= 0 AND parte < total_partes);

-- Decisión 8: las leyes fuera del corpus ("Ley Federal de Derechos") son
-- ordenamientos de nivel 'externa'. Existen solo como destino de una arista:
-- no tienen chunks ni fecha de publicación conocida, y no reglamentan a nadie
-- (como las leyes; un reglamento o la RMF sí apuntan a la ley que desarrollan).
ALTER TABLE ordenamientos
    DROP CONSTRAINT ordenamientos_nivel_check,
    DROP CONSTRAINT ordenamientos_check,
    ALTER COLUMN publicacion_dof DROP NOT NULL,
    ADD CONSTRAINT ordenamientos_nivel_check
        CHECK (nivel IN ('ley', 'reglamento', 'rmf', 'externa')),
    ADD CONSTRAINT ordenamientos_reglamenta_check
        CHECK ((nivel IN ('ley', 'externa')) = (reglamenta_a IS NULL)),
    ADD CONSTRAINT ordenamientos_publicacion_check
        CHECK ((nivel = 'externa') = (publicacion_dof IS NULL));

-- Una norma externa no tiene texto en el corpus: nunca hay chunks suyos.
ALTER TABLE chunks
    ADD CONSTRAINT chunks_nivel_check CHECK (nivel <> 'externa');
