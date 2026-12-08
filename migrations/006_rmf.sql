-- 006_rmf: la Resolución Miscelánea Fiscal como tercer nivel del corpus.
-- depends: 005_consumo_modelo

-- La RMF no reglamenta una sola ley (sus reglas desarrollan el CFF, la LISR, la LIVA y
-- otras), así que, como las leyes, no tiene `reglamenta_a`: sus vínculos con cada
-- artículo van en `referencias`, una arista por artículo de su fundamento.
ALTER TABLE ordenamientos
    DROP CONSTRAINT ordenamientos_reglamenta_check,
    ADD CONSTRAINT ordenamientos_reglamenta_check
        CHECK ((nivel = 'reglamento') = (reglamenta_a IS NOT NULL));

-- Una sola versión: la publicada en el DOF el 28-12-2025, sin modificaciones posteriores.
INSERT INTO ordenamientos (clave, nombre, nivel, reglamenta_a, publicacion_dof) VALUES
    ('RMF', 'Resolución Miscelánea Fiscal para 2026', 'rmf', NULL, '2025-12-28');
