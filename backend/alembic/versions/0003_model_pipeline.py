"""Model pipeline: ONNX export details, TensorRT build jobs, Triton deployment links.

Revision ID: 0003
Revises: 0002
"""
import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade():
    with op.batch_alter_table("onnx_exports") as b:
        b.add_column(sa.Column("user_id", sa.Integer(), nullable=True))
        b.add_column(sa.Column("graph", sa.JSON(), nullable=False, server_default=sa.text("'{}'")))
        b.add_column(sa.Column("label_agreement", sa.Float(), nullable=True))
        b.add_column(sa.Column("ort_ms", sa.Float(), nullable=True))
        b.add_column(sa.Column("size_bytes", sa.BigInteger(), nullable=False, server_default="0"))
        b.add_column(sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True))
        b.create_foreign_key("fk_onnx_user", "users", ["user_id"], ["id"], ondelete="SET NULL")
    with op.batch_alter_table("tensorrt_engines") as b:
        b.add_column(sa.Column("user_id", sa.Integer(), nullable=True))
        b.add_column(sa.Column("max_batch", sa.Integer(), nullable=False, server_default="64"))
        b.add_column(sa.Column("gpu_index", sa.Integer(), nullable=True))
        b.add_column(sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True))
        b.create_foreign_key("fk_trt_user", "users", ["user_id"], ["id"], ondelete="SET NULL")
    with op.batch_alter_table("deployments") as b:
        b.add_column(sa.Column("onnx_export_id", sa.Integer(), nullable=True))
        b.add_column(sa.Column("engine_id", sa.Integer(), nullable=True))
        b.add_column(sa.Column("message", sa.Text(), nullable=False, server_default=""))
        b.create_foreign_key("fk_dep_onnx", "onnx_exports", ["onnx_export_id"], ["id"], ondelete="SET NULL")
        b.create_foreign_key("fk_dep_engine", "tensorrt_engines", ["engine_id"], ["id"], ondelete="SET NULL")


def downgrade():
    with op.batch_alter_table("deployments") as b:
        b.drop_constraint("fk_dep_engine", type_="foreignkey")
        b.drop_constraint("fk_dep_onnx", type_="foreignkey")
        for c in ("message", "engine_id", "onnx_export_id"):
            b.drop_column(c)
    with op.batch_alter_table("tensorrt_engines") as b:
        b.drop_constraint("fk_trt_user", type_="foreignkey")
        for c in ("finished_at", "gpu_index", "max_batch", "user_id"):
            b.drop_column(c)
    with op.batch_alter_table("onnx_exports") as b:
        b.drop_constraint("fk_onnx_user", type_="foreignkey")
        for c in ("finished_at", "size_bytes", "ort_ms", "label_agreement", "graph", "user_id"):
            b.drop_column(c)
