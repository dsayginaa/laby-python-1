"""Простой учебный HTTP-сервис для ЛР3 (вариант AI/MLOps)."""

import hashlib
import os
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from lab1.jobs import JobExecutor, QueueFull
from lab1.storage import IdempotencyConflict, SQLiteStore


class Principal(BaseModel):
    role: Literal["student", "teacher"]
    user_id: str
    assignment_id: str | None = None


class SubmissionInput(BaseModel):
    submission_id: str = Field(min_length=1, max_length=100)
    assignment_id: str = Field(min_length=1, max_length=100)
    code: str = Field(min_length=1, max_length=100_000)
    ai_declaration: str = Field(default="", max_length=1_000)


class AnalysisInput(BaseModel):
    analyzer_id: str = "baseline"


class TeacherDecisionInput(BaseModel):
    outcome: Literal["no_issue", "needs_clarification", "policy_violation"]
    rationale: str = Field(default="", max_length=4_000)


class Service:
    def __init__(self, store, executor):
        self.store = store
        self.executor = executor

    @staticmethod
    def can_view(principal, submission):
        if principal.role == "student":
            return submission["owner_id"] == principal.user_id
        return submission["assignment_id"] == principal.assignment_id


def create_app(db_path=None, tokens=None, service=None):
    """Создаёт приложение. Путь к БД и токены удобно заменить в проверках."""
    database_path = Path(db_path or os.environ.get("LAB1_DB_PATH", "data/lab3.sqlite"))
    auth_tokens = tokens or {
        "student-demo-token": Principal(role="student", user_id="student-1",
                                         assignment_id="assignment-1"),
        "teacher-demo-token": Principal(role="teacher", user_id="teacher-1",
                                         assignment_id="assignment-1"),
        "other-student-token": Principal(role="student", user_id="student-2",
                                          assignment_id="assignment-1"),
        "other-teacher-token": Principal(role="teacher", user_id="teacher-2",
                                          assignment_id="assignment-2"),
    }
    current = service

    @asynccontextmanager
    async def lifespan(app):
        nonlocal current
        if current is None:
            store = SQLiteStore(database_path)
            current = Service(store, JobExecutor(store))
        app.state.service = current
        await current.executor.start()
        try:
            yield
        finally:
            await current.executor.stop()

    app = FastAPI(title="Учебный сервис анализа", version="1.0", lifespan=lifespan)
    bearer = HTTPBearer(auto_error=False)

    def get_principal(credentials: HTTPAuthorizationCredentials | None = Depends(bearer)):
        if credentials is None or credentials.credentials not in auth_tokens:
            raise HTTPException(status_code=401, detail="Нужен действующий учебный токен",
                                headers={"WWW-Authenticate": "Bearer"})
        return auth_tokens[credentials.credentials]

    def get_service():
        return app.state.service

    def get_visible_submission(submission_id, principal, service):
        submission = service.store.get_submission(submission_id)
        if submission is None or not service.can_view(principal, submission):
            # Не раскрываем, существует ли чужая сдача.
            raise HTTPException(status_code=404, detail="Объект не найден")
        return submission

    @app.get("/health/live")
    async def liveness():
        return {"status": "alive"}

    @app.get("/health/ready")
    async def readiness(service: Service = Depends(get_service)):
        try:
            service.store.ping()
        except sqlite3.Error:
            raise HTTPException(status_code=503, detail="Хранилище пока не готово") from None
        return {"status": "ready"}

    @app.get("/health")
    async def health():
        return {"status": "alive"}

    @app.get("/diagnostics")
    async def diagnostics(principal: Principal = Depends(get_principal),
                          service: Service = Depends(get_service)):
        if principal.role != "teacher":
            raise HTTPException(status_code=403, detail="Нужна роль преподавателя")
        return service.store.diagnostic_summary()

    @app.post("/submissions", status_code=status.HTTP_201_CREATED)
    async def submit(payload: SubmissionInput, principal: Principal = Depends(get_principal),
                     service: Service = Depends(get_service)):
        if principal.role != "student" or payload.assignment_id != principal.assignment_id:
            raise HTTPException(status_code=404, detail="Объект не найден")
        digest = hashlib.sha256(payload.code.encode("utf-8")).hexdigest()
        try:
            service.store.create_submission(payload.submission_id, principal.user_id,
                                            payload.assignment_id, payload.code, digest,
                                            payload.ai_declaration)
        except sqlite3.IntegrityError:
            raise HTTPException(status_code=409, detail="ID сдачи уже занят") from None
        return {"submission_id": payload.submission_id, "submission_hash": digest,
                "ai_declaration": payload.ai_declaration,
                "status": "saved"}

    @app.post("/submissions/{submission_id}/analysis", status_code=status.HTTP_202_ACCEPTED)
    async def start_analysis(submission_id: str, payload: AnalysisInput,
                             idempotency_key: str = Header(alias="Idempotency-Key", min_length=1,
                                                             max_length=200),
                             principal: Principal = Depends(get_principal),
                             service: Service = Depends(get_service)):
        submission = get_visible_submission(submission_id, principal, service)
        try:
            job, replayed = service.executor.enqueue(
                submission, principal.user_id, payload.analyzer_id, idempotency_key)
        except IdempotencyConflict as error:
            raise HTTPException(status_code=409, detail=str(error)) from None
        except QueueFull:
            raise HTTPException(status_code=429, detail="Очередь заполнена, повтори позже") from None
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from None
        return {"job_id": job["job_id"], "status": job["status"],
                "attempt_no": job["attempt_no"], "replayed": replayed}

    @app.get("/jobs/{job_id}")
    async def job_status(job_id: str, principal: Principal = Depends(get_principal),
                         service: Service = Depends(get_service)):
        job = service.store.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Объект не найден")
        submission = get_visible_submission(job["submission_id"], principal, service)
        del submission
        return {key: job[key] for key in (
            "job_id", "submission_id", "analyzer_id", "analyzer_version", "config_hash",
            "status", "attempt_no", "error_code", "created_at", "started_at", "finished_at",
            "report_id",
            "report",
        )}

    @app.get("/jobs/{job_id}/attempts")
    async def attempts(job_id: str, principal: Principal = Depends(get_principal),
                       service: Service = Depends(get_service)):
        job = service.store.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Объект не найден")
        get_visible_submission(job["submission_id"], principal, service)
        return {"job_id": job_id, "attempts": service.store.list_attempts(job_id)}

    @app.get("/submissions/{submission_id}/reports")
    async def reports(submission_id: str, principal: Principal = Depends(get_principal),
                      service: Service = Depends(get_service)):
        get_visible_submission(submission_id, principal, service)
        return {"submission_id": submission_id, "reports": service.store.list_reports(submission_id)}

    @app.post("/reports/{report_id}/decisions", status_code=status.HTTP_201_CREATED)
    async def teacher_decision(report_id: str, payload: TeacherDecisionInput,
                              principal: Principal = Depends(get_principal),
                              service: Service = Depends(get_service)):
        if principal.role != "teacher":
            raise HTTPException(status_code=403, detail="Решение может сохранить только преподаватель")
        context = service.store.report_owner_context(report_id)
        if context is None or context["assignment_id"] != principal.assignment_id:
            raise HTTPException(status_code=404, detail="Объект не найден")
        if payload.outcome == "policy_violation" and not payload.rationale.strip():
            raise HTTPException(status_code=422, detail="Для policy_violation нужно пояснение")
        return service.store.record_decision(report_id, principal.user_id,
                                             payload.outcome, payload.rationale)

    @app.get("/reports/{report_id}/decisions")
    async def decision_history(report_id: str, principal: Principal = Depends(get_principal),
                               service: Service = Depends(get_service)):
        context = service.store.report_owner_context(report_id)
        if context is None:
            raise HTTPException(status_code=404, detail="Объект не найден")
        if (principal.role == "student" and context["owner_id"] != principal.user_id) or (
                principal.role == "teacher" and context["assignment_id"] != principal.assignment_id):
            raise HTTPException(status_code=404, detail="Объект не найден")
        return {"report_id": report_id, "decisions": service.store.list_decisions(report_id)}

    @app.get("/submissions/{submission_id}/feedback")
    async def student_feedback(submission_id: str, principal: Principal = Depends(get_principal),
                               service: Service = Depends(get_service)):
        if principal.role != "student":
            raise HTTPException(status_code=403, detail="Этот маршрут предназначен студенту")
        get_visible_submission(submission_id, principal, service)
        return {"submission_id": submission_id,
                "reports": service.store.list_reports(submission_id),
                "teacher_decisions": service.store.decisions_for_submission(submission_id)}

    @app.post("/jobs/{job_id}/cancel")
    async def cancel_job(job_id: str, principal: Principal = Depends(get_principal),
                         service: Service = Depends(get_service)):
        job = service.store.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Объект не найден")
        get_visible_submission(job["submission_id"], principal, service)
        result = await service.executor.cancel(job_id)
        return {"job_id": job_id, "status": result["status"]}

    return app


app = create_app()


def run():
    import uvicorn

    uvicorn.run("lab1.api:app", host=os.environ.get("LAB1_HOST", "127.0.0.1"),
                port=int(os.environ.get("LAB1_PORT", "8000")), reload=False)


if __name__ == "__main__":
    run()
