from flask import Flask
from flask_cors import CORS
from flask_jwt_extended import JWTManager
from flask_sqlalchemy import SQLAlchemy
from flask_migrate import Migrate

db = SQLAlchemy()
jwt = JWTManager()
migrate = Migrate()

def create_app():
    app = Flask(__name__)

    CORS(app)

    app.config["JWT_SECRET_KEY"] = "tulika-secret-key"
    app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///tulika.db"
    app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

    db.init_app(app)
    jwt.init_app(app)
    migrate.init_app(app, db)

    # IMPORT ROUTES
    from app.routes.auth_routes import auth_bp
    from app.routes.analytics_routes import analytics_bp
    from app.routes.recommendation_routes import recommendation_bp

    app.register_blueprint(auth_bp)
    app.register_blueprint(analytics_bp)
    app.register_blueprint(recommendation_bp)

    with app.app_context():
        from app.models.user_model import User
        db.create_all()
        
        # Create default admin if no users exist
        if not User.query.first():
            admin = User(email="admin@tulikatours.com", password="password123")
            db.session.add(admin)
            db.session.commit()
            print("Default admin created: admin@tulikatours.com / password123")

    return app