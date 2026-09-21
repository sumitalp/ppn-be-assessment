# app/models.py
from datetime import datetime
from typing import List, Optional
from sqlalchemy import String, Text, DateTime, ForeignKey, Table, Column, Index
from sqlalchemy.orm import Mapped, mapped_column, relationship, DeclarativeBase
from pgvector.sqlalchemy import Vector

class Base(DeclarativeBase):
    pass

# M:N Junction Tables
paper_authors = Table(
    "paper_authors",
    Base.metadata,
    Column("paper_id", String(50), ForeignKey("papers.arxiv_id", ondelete="CASCADE"), primary_key=True),
    Column("author_id", ForeignKey("authors.id", ondelete="CASCADE"), primary_key=True),
    Index("idx_paper_authors_author_id", "author_id")
)

paper_categories = Table(
    "paper_categories",
    Base.metadata,
    Column("paper_id", String(50), ForeignKey("papers.arxiv_id", ondelete="CASCADE"), primary_key=True),
    Column("category_code", String(50), ForeignKey("categories.code", ondelete="CASCADE"), primary_key=True),
    Index("idx_paper_categories_category_code", "category_code")
)

class Paper(Base):
    __tablename__ = "papers"

    arxiv_id: Mapped[str] = mapped_column(String(50), primary_key=True)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    published_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    primary_category: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    doi: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    journal_ref: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    
    embedding: Mapped[Optional[List[float]]] = mapped_column(Vector(1536), nullable=True)

    authors: Mapped[List["Author"]] = relationship(
        "Author", secondary=paper_authors, back_populates="papers", lazy="selectin"
    )
    categories: Mapped[List["Category"]] = relationship(
        "Category", secondary=paper_categories, back_populates="papers", lazy="selectin"
    )

class Author(Base):
    __tablename__ = "authors"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True)

    papers: Mapped[List[Paper]] = relationship(
        "Paper", secondary=paper_authors, back_populates="authors", lazy="raise"
    )

class Category(Base):
    __tablename__ = "categories"

    code: Mapped[str] = mapped_column(String(50), primary_key=True)

    papers: Mapped[List[Paper]] = relationship(
        "Paper", secondary=paper_categories, back_populates="categories", lazy="raise"
    )
